"""Rebuild the matched-workload analysis from the public v2 aggregate counts. Standard library."""
from math import comb
from pathlib import Path
import json, csv, random, statistics

root = Path(__file__).resolve().parents[1]
e = json.loads((root/'v2/reports/evaluation.json').read_text(encoding="utf-8-sig"))
out = []
for cohort in ['internal','fresh']:
    result = e[cohort]
    c = result['binary']['confusion']
    E = c['fp'] + c['fn']
    for policy in ['research','demo_replay']:
        report = result[policy]
        N, K = report['total'], report['review_count']
        # Both bands straddle 0.5. A non-reviewed prediction retains the forced label.
        remaining = report['errors']
        found = E-remaining
        expected = E*K/N
        dist = [(x,comb(E,x)*comb(N-E,K-x)/comb(N,K))
                for x in range(max(0,K-N+E),min(E,K)+1)]
        def quantile(q):
            total=0
            for x,p in dist:
                total+=p
                if total>=q: return x
        rng = random.Random(42)
        draws = [sum(i<E for i in rng.sample(range(N),K)) for _ in range(10000)]
        out.append(dict(set=cohort,policy=policy,images=N,forced_errors=E,reviewed=K,
                     coverage=(N-K)/N,errors_in_review=found,capture=found/E,queue_yield=found/K,
                     random_exact=expected,random_simulated_seed42=statistics.mean(draws),
                     random_p025=quantile(.025),random_p975=quantile(.975),
                     lift=found/expected,expected_random_remaining=E-expected,
                     remaining=remaining,selective_error=remaining/(N-K),
                     single_queue_tail=sum(p for x,p in dist if x>=found)))
with (root/'evidence/review_comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for row in out:
    print(row['set'],row['policy'],row['errors_in_review'],row['random_exact'],row['lift'])
