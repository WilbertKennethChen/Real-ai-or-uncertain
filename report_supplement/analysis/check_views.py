"""Print aggregate comparisons only. Standard library, no training or inference.

python check_views.py PATH_TO_V2_ROOT PATH_TO_REVISED_RESULTS
V2_ROOT holds models/screen/policy.json and reports/evaluation.json.
REVISED_RESULTS holds {internal,fresh}/original.jsonl (restricted).
"""
import csv
import json
import math
import sys
from pathlib import Path

root, logs = map(Path, sys.argv[1:])
ev = json.loads((root / 'reports/evaluation.json').read_text(encoding='utf8'))
policy = json.loads((root / 'models/screen/policy.json').read_text(encoding='utf8'))
digest = '64f1f81fc29d10142b41e85a3cd5bb22493e0b2524245cdbc70ae7e55f4bf602'
assert ev['model_sha256'] == digest
assert ev['policy_version'] == policy['policy_version'] == 'screen-v2-a272124c3f40aa1d'
assert policy['thresholds'] == {'pass': .07, 'flag': .96}
meta = policy['artifacts'][digest]


def calibrated(z):
    return 1 / (1 + math.exp(-meta['calibrator_a'] * z - meta['calibrator_b']))


def action(p):
    return 'pass' if p <= .07 else 'flag' if p >= .96 else 'review'


def summarize(cohort, name, scores, y, decisions):
    n = len(y)
    ai = sum(y)
    fp = sum(v == 0 and p >= .5 for p, v in zip(scores, y))
    fn = sum(v == 1 and p < .5 for p, v in zip(scores, y))
    flagged = decisions.count('flag')
    k = decisions.count('review')
    forced_positive = sum(p >= .5 for p in scores)
    return dict(cohort=cohort, views=name, n=n, forced_fp=fp, forced_fn=fn,
                balanced_accuracy_pct=round(100-50*(fp/(n-ai)+fn/ai), 4),
                referrals=k, genuine_flags=sum(d=='flag' and v==0 for d,v in zip(decisions,y)),
                ai_passes=sum(d=='pass' and v==1 for d,v in zip(decisions,y)),
                ai_flags=sum(d=='flag' and v==1 for d,v in zip(decisions,y)),
                checked_if_all_flags_verified=k+flagged,
                random_expected_checked_at_same_referrals=round(k+(n-k)*forced_positive/n,4))


out = []
for cohort in ('internal', 'fresh'):
    saved = ev[cohort]
    rows = [json.loads(l) for l in (logs/cohort/'original.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == saved['research']['total'] == len({r['image_id'] for r in rows})
    y = [r['label'] for r in rows]
    assert set(y) == {0,1}
    global_only, full = [], []
    for r in rows:
        assert r['model_version']==digest and r['policy_version']==ev['policy_version']
        assert r['manifest_version']==saved['manifest_sha256'] and r['condition']=='original'
        assert min(r['width'],r['height']) >= 128
        assert r['reason'] in {'below_t_pass','above_t_flag','in_review_band'}
        global_only.append(calibrated(r['global_logit']))
        full.append(calibrated(max([r['global_logit'], *r['local_logits']])))
        assert abs(full[-1]-r['score_calibrated']) < 1e-9 and action(full[-1])==r['decision']
    assert all(g <= p for g,p in zip(global_only, full))
    for name, scores in [('global_with_native',global_only), ('max_with_native',full)]:
        out.append(summarize(cohort,name,scores,y,list(map(action,scores))))
    assert out[-1]['forced_fp'] == saved['binary']['confusion']['fp']
    assert out[-1]['forced_fn'] == saved['binary']['confusion']['fn']
    assert out[-1]['referrals'] == saved['research']['review_count']
    assert out[-1]['genuine_flags']+out[-1]['ai_passes'] == saved['research']['errors']

writer = csv.DictWriter(sys.stdout, fieldnames=out[0], lineterminator='\n')
writer.writeheader()
writer.writerows(out)
