"""Optional private replay: python analysis/verify_saved.py /path/to/outputs/screen/revised
Consumes frozen original.jsonl files. Only aggregate counts leave memory."""
import csv, math, statistics as st, json, sys
from collections import defaultdict, Counter
from pathlib import Path
root = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1])
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
e=read(root/'v2/reports/evaluation.json')
meta=read(root/'v2/models/screen/policy.json')['artifacts'][e['model_sha256']]
tables=defaultdict(list)
prior=set()
for name in ('internal','fresh'):
    d=e[name]
    items=[json.loads(l) for l in (data/name/'original.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(items)==len({r['image_id'] for r in items})==d['research']['total']
    groups={r['group_id'] for r in items}
    assert not groups & prior
    prior.update(groups)
    for r in items:
        assert r['model_version']==e['model_sha256'] and r['policy_version']==e['policy_version']
        assert r['condition']=='original' and r['manifest_version']==d['manifest_sha256']
        logits=[r['global_logit']]+r['local_logits']
        z=meta['calibrator_a']*max(logits)+meta['calibrator_b']
        p=1/(1+math.exp(-z))
        assert abs(p-r['score_calibrated'])<1e-9
        r['p']=p
        r['local_won']=max(logits)>logits[0]
        r['correct']=int((p>=.5)==r['label'])
        r['band']=min(9,int(p*10))
        r['kind']='AI' if r['label'] else 'genuine'
        r['origin']=r['generator'] if name=='fresh' and r['label'] else r['source']
        for mode,l,h in [('research',.07,.96),('demo_replay',.15,.8)]:
            action='review' if min(r['width'],r['height'])<128 else 'pass' if p<=l else 'flag' if p>=h else 'review'
            if mode=='research': assert action==r['decision']
            r[mode]=action
    for mode in ['research','demo_replay']:
        for y,label in enumerate(['genuine','ai']):
            counts=Counter(r[mode] for r in items if r['label']==y)
            assert all(counts[k]==v for k,v in d[mode]['counts_by_true_label'][label].items())
    confusion=Counter(('tp' if r['label'] else 'fp') if r['p']>=.5 else ('fn' if r['label'] else 'tn') for r in items)
    assert dict(confusion)==d['binary']['confusion']
    assert abs(st.mean((r['p']-r['label'])**2 for r in items)-d['binary']['brier'])<1e-8
    print(name,len(items),len(groups),confusion)
    pairs=defaultdict(dict)
    for r in items:
        pair=pairs[r['group_id']]
        assert r['label'] not in pair
        pair[r['label']]=r
    outcomes=defaultdict(list)
    for pair in pairs.values():
        if len(pair)!=2:continue
        g,a=pair[0],pair[1]
        tag=a['origin'] if name=='fresh' else a['subtype']
        for k in [tag,'all pairs']:
            outcomes[k].append((a['p']-g['p'],int(g['correct'] and a['correct'])))
    for tag,values in outcomes.items():
        tables['pairs'].append(dict(cohort=name,stratum=tag,pairs=len(values),
            ai_higher=sum(x>0 for x,y in values),equal=sum(x==0 for x,y in values),
            genuine_higher=sum(x<0 for x,y in values),both_correct_at_half=sum(y for x,y in values)))
    for key in ['subtype','origin','band','kind','view_count','domain']:
        for val in sorted({r[key] for r in items}):
            selected=[r for r in items if r[key]==val]
            for y in (0,1):
                rows=[r for r in selected if r['label']==y]
                if not rows:continue
                tables[key].append(dict(cohort=name,stratum=val,label=y,n=len(rows),
                    mean_score=st.mean(r['p'] for r in rows),correct=sum(r['correct'] for r in rows),
                    local_higher=sum(r['local_won'] for r in rows),
                    **{m+'_'+a:sum(r[m]==a for r in rows) for m in ('research','demo_replay') for a in ['pass','review','flag']}))
for key,metrics in tables.items():
    with (root/'evidence'/('by_'+key+'.csv')).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
