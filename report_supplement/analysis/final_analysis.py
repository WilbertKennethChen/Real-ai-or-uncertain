"""Run on private v2 score files only. Publish aggregate tables, never row data.
python analysis/final_analysis.py PATH_TO_REVISED_RESULTS
Requires NumPy. No inference, refitting, or cutoff selection.
"""
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

root = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1])
ev = json.loads((root / "v2/reports/evaluation.json").read_text())
policy = json.loads((root / "v2/models/screen/policy.json").read_text())
meta = policy["artifacts"][ev["model_sha256"]]
tables = defaultdict(list)
draws = 10000

for cohort in ("internal", "fresh"):
    d = ev[cohort]
    rows = [json.loads(line) for line in (data/cohort/"original.jsonl").read_text().splitlines()]
    n = len(rows)
    assert n == d["research"]["total"] == len({r["image_id"] for r in rows})
    for r in rows:
        assert r["model_version"] == ev["model_sha256"] and r["condition"] == "original"
        assert r["policy_version"] == ev["policy_version"] == policy["policy_version"]
        assert r["manifest_version"] == d["manifest_sha256"]
        assert r["reason"] in ("in_review_band", "below_t_pass", "above_t_flag")
        assert min(r["width"], r["height"]) >= 128
    p = np.array([r["score_calibrated"] for r in rows])
    z = np.array([max([r["global_logit"], *r["local_logits"]]) for r in rows])
    np.testing.assert_allclose(p, 1/(1+np.exp(-meta["calibrator_a"]*z-meta["calibrator_b"])), atol=1e-9, rtol=0)
    y = np.array([r["label"] for r in rows], dtype=int)
    assert set(y) == {0, 1}
    pred = p >= .5
    error = pred != y
    fp = pred & (y == 0)
    fn = ~pred & (y == 1)
    assert (int(fp.sum()), int(fn.sum())) == (d["binary"]["confusion"]["fp"],d["binary"]["confusion"]["fn"])
    # Margin ranking is a diagnostic. The fixed policies are separate markers.
    margin = abs(p - .5)
    assert len(np.unique(margin)) == n, "These cohorts have no ties. Define tie handling for new data."
    order = np.argsort(-margin)
    for pct in range(1,101):
        k = round(n*pct/100)
        kept = order[:k]
        tables["risk_coverage"].append(dict(cohort=cohort, target_pct=pct, retained=k, total=n,
            coverage=k/n, errors=int(error[kept].sum()), risk=error[kept].mean(),
            random_expected_risk=error.mean()))
    # Reliability for the positive class (AI), including the score 1 in the last bin.
    bin_id = np.minimum((10*p).astype(int),9)
    ece = 0.
    for i in range(10):
        mask = bin_id == i
        m = int(mask.sum())
        a = float(p[mask].mean()) if m else None
        b = float(y[mask].mean()) if m else None
        gap = abs(a-b) if m else None
        if m:
            ece += m*gap/n
        tables["reliability"].append(dict(cohort=cohort,low=i/10,high=(i+1)/10,n=m,
            actual_ai=int(y[mask].sum()), mean_score=a, observed_ai_fraction=b, absolute_gap=gap))
    brier = np.mean((p-y)**2)
    assert abs(brier-d["binary"]["brier"]) < 1e-10
    tables["score_quality"].append(dict(cohort=cohort,n=n,mean_score=p.mean(),ai_prevalence=y.mean(),
        ece_10=ece,brier=brier))
    for mode,limits in [("research",(.07,.96)),("demo_replay",(.15,.80))]:
        refer = (p>limits[0]) & (p<limits[1])
        assert int(refer.sum()) == d[mode]["review_count"]
        for kind,mask in [("false_flag",fp),("ai_pass",fn),("all_errors",error)]:
            observed = int((mask & ~refer).sum())
            random_mean = int(mask.sum()) * int((~refer).sum())/n
            tables["review_by_error"].append(dict(cohort=cohort,policy=mode,error_type=kind,
                n=n,reviewed=int(refer.sum()),forced=int(mask.sum()),errors_referred=int((mask & refer).sum()),
                actual_remaining=observed,random_expected_remaining=random_mean,
                actual_minus_random=observed-random_mean))
        assert int((error & ~refer).sum()) == d[mode]["errors"]
    # Percentile CIs from resampling intact image groups within each cohort.
    review = (p>.07) & (p<.96)
    idx = np.unique([r["group_id"] for r in rows],return_inverse=True)[1]
    columns = [np.ones(n),1-y,y,fp,fn,review,fp & ~review,fn & ~review,(p-y)**2]
    totals = np.stack([np.bincount(idx,weights=x) for x in columns],axis=1)
    g = len(totals)
    def metrics(t):
        size,neg,pos,fpos,fneg,k,ff,miss,se = t.T
        wrong = fpos + fneg
        answered = size-k
        return dict(accuracy=1-wrong/size,balanced_accuracy=1-.5*(fpos/neg+fneg/pos),
            genuine_recall=1-fpos/neg,ai_recall=1-fneg/pos,brier=se/size,
            research_review_rate=k/size, research_selective_error=(ff+miss)/answered,
            research_error_capture=np.divide(wrong-ff-miss,wrong,out=np.full_like(wrong,np.nan),where=wrong>0),
            delta_false_flags_per_100=(ff-fpos*answered/size)*100/size,
            delta_ai_passes_per_100=(miss-fneg*answered/size)*100/size,
            delta_errors_per_100=(ff+miss-wrong*answered/size)*100/size)
    base = metrics(totals.sum(axis=0,keepdims=True))
    rng = np.random.default_rng(42)
    resampled = np.vstack([totals[rng.integers(g,size=(200,g))].sum(axis=1)
                           for _ in range(draws//200)])
    for key,rep in metrics(resampled).items():
        valid = rep[np.isfinite(rep)]
        lo,hi = np.percentile(valid,[2.5,97.5])
        tables["group_intervals"].append(dict(cohort=cohort,groups=g,metric=key,estimate=base[key][0],
            lower95=lo,upper95=hi,valid_draws=len(valid)))
    print(cohort,n,g,"groups", "ECE",round(ece,5))

for name, lines in tables.items():
    with (root/"evidence"/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
