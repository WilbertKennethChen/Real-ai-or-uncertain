"""Standard-library consistency checks on the report supplement. No private files."""
from pathlib import Path
import csv, json
from math import isclose

root = Path(__file__).resolve().parents[1]
def data(name):
    with (root/'evidence'/(name+'.csv')).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))

def one(table, **fields):
    row, = [r for r in data(table) if all(r[k]==v for k,v in fields.items())]
    return row

def count(row,*keys):
    return sum(int(row[k]) for k in keys)

ev=json.loads((root/'v2/reports/evaluation.json').read_text())
for c in ('internal','fresh'):
    orig=ev[c]
    f=orig['binary']['confusion']
    neg,pos=f['tn']+f['fp'],f['fn']+f['tp']
    n=neg+pos
    for cond in ('original','jpeg95','jpeg75'):
        s=one('jpeg_rescore',cohort=c,condition=cond)
        assert count(s,'genuine_pass','genuine_review','genuine_flag')==neg
        assert count(s,'ai_pass','ai_review','ai_flag')==pos
        assert isclose(float(s['balanced_accuracy']),(1-int(s['fp'])/neg+int(s['tp'])/pos)/2)
        if cond=='original':
            for key in ('auroc','balanced_accuracy'):
                assert isclose(float(s[key]),orig['binary'][key])
            assert count(s,'genuine_review','ai_review')==orig['research']['review_count']
        for y,prefix in enumerate(('genuine','ai')):
            group=one('jpeg_subgroups',cohort=c,condition=cond,group='all',label=str(y))
            assert int(group['called_ai'])==int(s['tp' if y else 'fp'])
            if cond!='original':
                moves=[r for r in data('jpeg_transitions') if r['cohort']==c and r['condition']==cond and int(r['label'])==y]
            for a in ('pass','review','flag'):
                assert int(group[a])==int(s[prefix+'_'+a])
                if cond!='original':
                    assert sum(int(r['n']) for r in moves if r['after']==a)==int(group[a])
                    assert sum(int(r['n']) for r in moves if r['original']==a)==orig['research']['counts_by_true_label'][prefix][a]
    a=one('jpeg_agreement',cohort=c)
    assert int(a['n'])==n and count(a,'original_label_changes','original_action_changes')==0
    views=one('view_comparison',cohort=c,views='max_with_native')
    k=orig['research']['review_count']
    assert int(views['referrals'])==k
    assert abs(float(views['random_expected_checked_at_same_referrals'])-(k+(n-k)*(f['tp']+f['fp'])/n))<.0001
    rr=one('review_comparison',set=c,policy='research')
    assert isclose(float(rr['random_exact']),k*(f['fp']+f['fn'])/n)
    for kind,num in [('false_flag',f['fp']),('ai_pass',f['fn'])]:
        r=one('review_by_error',cohort=c,policy='research',error_type=kind)
        assert isclose(float(r['random_expected_remaining']),num*(n-k)/n)
    print(c, 'verified', n, 'originals and two JPEG conditions')

for r in data('jpeg_trace_rule'):
    tn,fp,fn,tp=[int(r[k]) for k in ('tn','fp','fn','tp')]
    assert isclose(float(r['balanced_accuracy']),(tn/(tn+fp)+tp/(tp+fn))/2)
for cond,rev,flags in [('original',190,452),('half_size',500,309),('webp85',847,116),('jpeg75',861,34)]:
    items=[r for r in data('validation_robustness') if r['condition']==cond]
    assert sum(int(r['review']) for r in items)==rev
    assert sum(int(r['flag']) for r in items if not r['subtype'].startswith('genuine'))==flags
print('Verified aggregate checks. This does not validate labels or reproduce inference.')
