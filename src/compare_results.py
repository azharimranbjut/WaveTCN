"""Compare a re-run (results/rerun.json) with the published results."""
import os, json

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
paper = json.load(open(os.path.join(ROOT, 'results', 'results.json')))
rerun = json.load(open(os.path.join(ROOT, 'results', 'rerun.json')))
n_same = n_diff = 0
for N, models in rerun.get('per_length', {}).items():
    for m, r in models.items():
        p = paper['per_length'].get(N, {}).get(m)
        if p is None or p.get('acc') is None:
            continue
        same = r == p
        n_same += same; n_diff += not same
        print(f'N={N:<4} {m:9s} paper acc={p["acc"]:6.2f}  rerun acc={r["acc"]:6.2f}  '
              f'{"identical" if same else "differs"}')
for tag, r in rerun.get('ablation', {}).items():
    p = paper['ablation'][tag]
    same = r == p
    n_same += same; n_diff += not same
    print(f'ablation {tag:7s} paper acc={p["acc"]:6.2f}  rerun acc={r["acc"]:6.2f}  '
          f'{"identical" if same else "differs"}')
print(f'\n{n_same} identical, {n_diff} different')
