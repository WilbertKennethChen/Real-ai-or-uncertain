"""Post hoc checks only, no training. See the revision brief for reproduction.
python -B analysis/verify_jpeg.py PINNED_V2_ROOT PRIVATE_PROJECT_ROOT OUTPUT_FOLDER
The second argument has data/ and outputs/screen/revised/. No image is saved.
"""
import csv, hashlib, io, json, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import PIL, onnxruntime
from PIL import Image

root, private, out = [Path(s).resolve() for s in sys.argv[1:]]
sys.path.insert(0, str(root))
from src.inference import Predictor
from src.preprocessing import decode_image
from src.detail import density_map

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def manifest(path, expected):
    assert sha(path.read_bytes()) == expected
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    out.mkdir(exist_ok=True,parents=True)
    with (out/(name+'.csv')).open('w', newline='',encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

ev = read(root/'reports/evaluation.json')
model = Predictor(threads=1)
assert model.version == ev['model_sha256'] == '64f1f81fc29d10142b41e85a3cd5bb22493e0b2524245cdbc70ae7e55f4bf602'
assert model.policy_version == ev['policy_version'] == 'screen-v2-a272124c3f40aa1d'
print('Pillow, NumPy, ORT',PIL.__version__,np.__version__,onnxruntime.__version__,flush=True)
meta = read(root/'models/screen/policy.json')['artifacts'][model.version]
screen = private/'outputs/screen'
baseline, results, subgroups, transitions, formats, agreement, mix = [],[],[],[],[],[],[]

def rule_table(cohort, items):
    tn, fp, fn, tp = (sum((y,z)==(a,b) for y,z in items) for a,b in [(0,0),(0,1),(1,0),(1,1)])
    baseline.append(dict(cohort=cohort,tn=tn,fp=fp,fn=fn,tp=tp,balanced_accuracy=(tn/(tn+fp)+tp/(tp+fn))/2))
    print(baseline[-1],flush=True)

# Native feature 6 is the maximum off-lattice pixel density over blocks.
# A positive value is equivalent to at least one qualifying pixel.
dev = defaultdict(list)
generators = Counter()
for folder, attr in [('supervised','development'),('mobile','mobile'),('camera','camera')]:
    key=meta[attr+'_sha256']
    rows=manifest(private/'data'/folder/'development.csv',key)
    cache=screen if folder=='supervised' else screen/folder
    with np.load(cache/'native-original.npz',allow_pickle=False) as data:
        assert str(data['manifest'])==key and data['x'].shape==(len(rows),142)
        mask=data['x'][:,6]>0
    for r,b in zip(rows,mask,strict=True):
        if r['group_id'] not in meta['excluded_groups']:
            dev[r['split']].append((int(r['label']),bool(b)))
            if r['split']=='train' and int(r['label']):
                generators[r['subtype'],r['source'],r['generator'] or 'unspecified']+=1
for split,n in [('train',5153),('val',1042)]:
    assert len(dev[split])==n
    rule_table(split,dev[split])
for (s,source,g),n in sorted(generators.items()):
    mix.append(dict(subtype=s,source=source,generator=g,images=n))
save('training_sources',mix)

for cohort,folder,name in [('internal','supervised','test.csv'),('fresh','external_pairs','fresh.csv')]:
    ref=ev[cohort]
    base=private/'data'/folder
    records=manifest(base/name,ref['manifest_sha256'])
    lookup={r['image_id']:r for r in records}
    assert len(records)==len(lookup)
    saved=[json.loads(l) for l in (screen/'revised'/cohort/'original.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(saved)==ref['research']['total']==len({r['image_id'] for r in saved})
    def check(r):
        orig=lookup[r['image_id']]
        assert r['policy_version']==model.policy_version and r['model_version']==model.version
        assert r['manifest_version']==ref['manifest_sha256'] and r['condition']=='original'
        assert int(orig['label'])==r['label'] and orig['group_id']==r['group_id']
        p=(base/orig['relative_path']).resolve()
        assert p.is_relative_to(base.resolve())
        b=p.read_bytes()
        assert sha(b)==orig['sha256']
        with Image.open(io.BytesIO(b)) as image:
            fmt=image.format
        rgb=decode_image(b)
        rule=bool(density_map(rgb).max()>0)
        res=[]
        for q in [None,95,75]:
            if q is not None:
                buf=io.BytesIO()
                rgb.save(buf,'JPEG',quality=q)
                b=buf.getvalue()
            reply=model.predict(b)
            assert reply['status']=='ok' and reply['manipulation_score'] is not None
            score=reply['manipulation_score']
            if q is None:
                assert reply['decision']==r['decision'] and (score>=.5)==(r['score_calibrated']>=.5)
            res.append((score,reply['decision']))
        return r,fmt,rule,res
    checked=[]
    with ThreadPoolExecutor(5) as pool:
        for i,item in enumerate(pool.map(check,saved),1):
            checked.append(item)
            if i%100==0: print(cohort,i,flush=True)
    rule_table(cohort,[(r['label'],b) for r,f,b,v in checked])
    drift=max(abs(v[0][0]-r['score_calibrated']) for r,f,b,v in checked)
    print('maximum absolute score drift',drift,flush=True)
    assert drift<1e-4
    same=sum(b==(r['score_calibrated']>=.5) for r,f,b,v in checked)
    fixed=sum(not r['label'] and b and r['score_calibrated']<.5 for r,f,b,v in checked)
    agreement.append(dict(cohort=cohort,n=len(checked),matching_labels=same,genuine_rule_errors_corrected=fixed,
                          max_original_score_drift=drift,original_label_changes=0,original_action_changes=0))
    counts=Counter()
    for r,f,b,v in checked:
        for source in ('all',r['source']):
            counts[source,f,r['label']]+=1
    for (source,f,y),n in sorted(counts.items()):
        formats.append(dict(cohort=cohort,source=source,format=f,label=y,n=n,
            correct=sum((source=='all' or r['source']==source) and fmt==f and r['label']==y
                        and (r['score_calibrated']>=.5)==y for r,fmt,b,v in checked)))
    for j,cond in enumerate(('original','jpeg95','jpeg75')):
        groups=defaultdict(list)
        moves=Counter()
        for r,f,b,v in checked:
            y=r['label']
            for group in ('all',r['subtype'],*([r['generator']] if cohort=='fresh' and y else [])):
                groups[y,group].append(v[j])
            if j:
                moves[y,v[0][1],v[j][1]]+=1
        for (y,g),seq in sorted(groups.items()):
            subgroups.append(dict(cohort=cohort,condition=cond,label=y,group=g,n=len(seq),
                called_ai=sum(s>=.5 for s,d in seq),**{a:sum(d==a for s,d in seq) for a in ['pass','review','flag']}))
        for (y,a,b),n in sorted(moves.items()):
            transitions.append(dict(cohort=cohort,condition=cond,label=y,original=a,after=b,n=n))
        neg,pos=[np.array([s for s,d in groups[y,'all']]) for y in [0,1]]
        auc=float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean())
        ba=float(((neg<.5).mean()+(pos>=.5).mean())/2)
        line=dict(cohort=cohort,condition=cond,balanced_accuracy=ba,auroc=auc,
                  fp=int((neg>=.5).sum()),tp=int((pos>=.5).sum()))
        for y,prefix in enumerate(('genuine','ai')):
            for a in ['pass','review','flag']:
                line[prefix+'_'+a]=sum(d==a for s,d in groups[y,'all'])
        results.append(line)
        print(line,flush=True)
    for name,table in [('jpeg_trace_rule',baseline),('jpeg_rescore',results),('jpeg_subgroups',subgroups),
                       ('jpeg_transitions',transitions),('image_formats',formats),('jpeg_agreement',agreement)]:
        save(name,table)
