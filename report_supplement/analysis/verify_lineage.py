"""Verify historical context without fitting. Standard library + pinned v2 environment.
python -B analysis/verify_lineage.py PINNED_V2_ROOT PRIVATE_PROJECT_ROOT PRIVATE_CANDIDATE_ZIP OUT
"""
import csv, io, sys, hashlib, json, zipfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

root,project,archive,out = (Path(x).resolve() for x in sys.argv[1:])
sys.path.insert(0,str(root))
from src.detail import density_map
from src.preprocessing import decode_image

def load(p):
    return json.loads(p.read_text(encoding='utf8'))
def digest(data):
    return hashlib.sha256(data).hexdigest()
def table(b):
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))

ev=load(root/'reports/evaluation.json')
meta=load(root/'models/screen/policy.json')['artifacts'][ev['model_sha256']]
assert digest((root/'models/model_fp32.onnx').read_bytes())==meta['parent_sha256']
pilot=load(root/'models/best_model_metadata.json')
assert pilot['stage']=='partial_finetune' and pilot['config']['pretrained']
assert digest((root/'models/best_model.pth').read_bytes())==pilot['sha256']
assert pilot['config']['manifest_version']==load(root/'docs/member2/data_integrity_summary.json')['manifest_sha256']
checks=table((root/'docs/member4/results/mask_checks.csv').read_bytes())
ids={r[k] for r in checks if r['split']=='train' for k in ['image_id','original_id']}
with zipfile.ZipFile(archive) as z:
    inventory=z.read(next(n for n in z.namelist() if n.endswith('manifest_with_audit.csv')))
assert digest(inventory)==load(root/'scripts/scope_review.json')['inventory_sha256']
rows=[r for r in table(inventory) if r['image_id'] in ids]
assert len(rows)==len(ids)==550 and all(r['proposed_split']=='train' for r in rows)
old_hash={r['sha256'] for r in rows}
data=project/'data'
stats={'pilot_train_ids':len(ids)}
for sub,key in [('supervised/development',meta['development_sha256']),('supervised/test',ev['internal']['manifest_sha256']),
                ('external_pairs/fresh',ev['fresh']['manifest_sha256'])]:
    b=(data/(sub+'.csv')).read_bytes()
    assert digest(b)==key
    part=table(b)
    for split in sorted({r['split'] for r in part}):
        subrows=[r for r in part if r['split']==split]
        stats['pilot_id_matches_'+split]=sum(r['image_id'] in ids for r in subrows)
        stats['pilot_hash_matches_'+split]=sum(r['sha256'] in old_hash for r in subrows)

screen=project/'outputs/screen'
first=screen/'initial-package'
h=digest((first/'screen.onnx').read_bytes())
assert h=='1832f98f425b2b027e57febc2e64f2ac09a1a9bc2e8ed9c549d3cdee3147c9d7'
policy=load(first/'policy.json')
assert h in policy['artifacts']
dest=data/'external_pairs'
b=(dest/'inventory.csv').read_bytes()
lookup={r['image_id']:r for r in table(b)}
logs=[json.loads(s) for s in (screen/'external/original.jsonl').read_text(encoding='utf8').splitlines()]
assert len(logs)==len({r['image_id'] for r in logs})==418
assert not {r['group_id'] for r in logs} & {r['group_id'] for r in part}
def check(r):
    assert r['manifest_version']==digest(b) and r['model_version']==h and r['policy_version']==policy['policy_version']
    o=lookup[r['image_id']]
    assert r['label']==int(o['label']) and r['condition']=='original'
    assert o['generator']=='Firefly' if r['label'] else o['source']=='RAISE-1K'
    p=(dest/o['relative_path']).resolve()
    assert p.is_relative_to(dest)
    buf=p.read_bytes()
    assert digest(buf)==o['sha256']
    return r['label'],int((r['score_calibrated']>=.5)==r['label']),int(density_map(decode_image(buf)).max()>0)
with ThreadPoolExecutor(4) as pool:
    counts=Counter(pool.map(check,logs))
for y,key in enumerate(('raise','firefly')):
    for field,j in [('total',0),('correct',1),('off_lattice',2)]:
        stats[key+'_'+field]=sum(n for pair,n in counts.items() if pair[0]==y and (j==0 or pair[j]))
stats['earlier_model_sha256']=h
print(stats)
out.mkdir(parents=True,exist_ok=True)
(out/'lineage.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
