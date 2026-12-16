"""Score matched validation pairs after training, keeping masks out of inference."""
import csv
import hashlib
import json
import math
from pathlib import Path
from scripts.diagnose_masks import BANDS, write_csv

out = Path("docs/member4/results")
fit = Path("outputs/m4/fit")


def read(name):
    with (out/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    n = len(rows)
    tp = sum(b >= 0 for a,b in rows)
    fp = sum(a >= 0 for a,b in rows)
    higher = sum(b > a for a,b in rows)
    ties = sum(b == a for a,b in rows)
    wins = sum((b > a) + 0.5*(b == a) for _,b in rows for a,_ in rows)
    return dict(pairs=n, hits=tp, false_flags=fp, recall=tp/n if n else "",
                specificity=1-fp/n if n else "", balanced_accuracy=(tp+n-fp)/(2*n) if n else "",
                auc=wins/(n*n) if n else "", edit_higher=higher, ties=ties,
                edit_lower=n-higher-ties, both_correct=sum(a<0<=b for a,b in rows))


def main():
    areas={r["image_id"]:r for r in read("validation_areas.csv")}
    pairs=read("pairs.csv")
    assert len(areas)==116 and len(pairs)==58
    stats, history, paired = [], [], []
    for arm in ("grid","mixture"):
        checkpoint=hashlib.sha256((fit/(arm+".pth")).read_bytes()).hexdigest()
        raw=(fit/(arm+".jsonl")).read_text().splitlines()
        scores={r["image_id"]:r for r in map(json.loads,raw)}
        assert scores.keys()==areas.keys() and len(raw)==116
        for k,r in scores.items():
            assert r["model_version"]==checkpoint and r["split"]=="val"
            assert r["group_id"]==areas[k]["group_id"] and r["subtype"]==areas[k]["subtype"]
            assert r["label"]==int(r["subtype"].startswith("edited"))
            assert all(map(math.isfinite,[r["global_logit"],*r["local_logits"]]))
        meta=json.loads((fit/(arm+".json")).read_text())
        for epoch in meta["history"]:
            counts=epoch["counts"]
            assert sum(counts.values())==275 and epoch["views"]==1100
            history.append(dict(arm=arm,epoch=epoch["epoch"],loss=epoch["loss"],
                grid=counts.get("grid",0),native=counts.get("native",0),fallback=counts.get("global",0),
                views=epoch["views"]))
        for rule in ("maximum","whole"):
            def score(i):
                r=scores[i]
                return max([r["global_logit"],*r["local_logits"]]) if rule=="maximum" else r["global_logit"]
            groups={"all":[],"edited_document":[],"edited_photo":[]}
            for field in ("area_bucket","region_inclusive_bucket"):
                for band in BANDS:
                    groups[field+"/"+band]=[]
            for pair in pairs:
                k=pair["edit_id"]
                a,b=score(pair["original_id"]),score(k)
                paired.append(dict(arm=arm,rule=rule,group_id=pair["group_id"],edit_id=k,
                                   original_id=pair["original_id"],original_logit=a,edit_logit=b))
                for key in ["all",pair["subtype"]]+[f+"/"+areas[k][f] for f in ("area_bucket","region_inclusive_bucket")]:
                    groups[key].append((a,b))
            for key,rows in groups.items():
                metrics=summarize(rows)
                stats.append(dict(arm=arm,rule=rule,group=key,**metrics))
                if key=="all" and rule=="maximum":
                    assert math.isclose(metrics["balanced_accuracy"],meta["balanced_accuracy"])
                    print(arm,metrics)
    write_csv(out/"fit_metrics.csv",stats)
    write_csv(out/"fit_epochs.csv",history)
    write_csv(out/"fit_pairs.csv",paired)


if __name__=="__main__":
    main()
