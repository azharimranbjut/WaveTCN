"""Ablation and sensitivity study at N=128 on an independent dataset (seed 7).

Usage:
    python src/run_ablation.py <tag>
Tags: full, no_se, no_res, no_cwt, cwt_rf, J8, J16, L2, L3, L6
Run each tag in its own process, as in reproduce.sh.
"""
import sys, os, json
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

N = 128
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rerun.json')
d = json.load(open(OUT)) if os.path.exists(OUT) else {}
d.setdefault('ablation', {})
TAG = sys.argv[1]

X, y = E.gen_dataset(N, rng=np.random.default_rng(7))
(Xtr, ytr), (Xva, yva), (Xte, yte) = E.split(X, y, rng=np.random.default_rng(7))
mu, sd = Xtr.mean(), Xtr.std()
Ztr, Zva, Zte = (E.zscore_rows(A, mu, sd) for A in (Xtr, Xva, Xte))


def run_wt(J=32, L=4, residual=True, se=True):
    torch.manual_seed(1)
    Wtr, Wva, Wte = (E.cwt_tensor(A, J, mu, sd) for A in (Xtr, Xva, Xte))
    m = E.train_torch(E.WaveTCN(in_ch=J, L=L, residual=residual, se=se), Wtr, ytr, Wva, yva, epochs=20)
    return E.eval_torch(m, Wte, yte, Wva, yva)[0]


if TAG == 'full':
    res = run_wt()
elif TAG == 'no_se':
    res = run_wt(se=False)
elif TAG == 'no_res':
    res = run_wt(residual=False)
elif TAG == 'no_cwt':                       # same backbone on the raw sequence
    torch.manual_seed(1)
    m = E.train_torch(E.WaveTCN(in_ch=1, L=4, residual=True, se=False),
                      Ztr[:, None, :], ytr, Zva[:, None, :], yva, epochs=20)
    res = E.eval_torch(m, Zte[:, None, :], yte, Zva[:, None, :], yva)[0]
elif TAG == 'cwt_rf':                       # random forest on time-averaged CWT energies
    def energy(A): return E.cwt_tensor(A, 32, mu, sd).mean(axis=2)
    rf = RandomForestClassifier(200, random_state=0).fit(energy(Xtr), ytr)
    res = E.metrics(yte, rf.predict(energy(Xte)), rf.predict_proba(energy(Xte))[:, 1])
elif TAG.startswith('J'):
    res = run_wt(J=int(TAG[1:]))
elif TAG.startswith('L'):
    res = run_wt(L=int(TAG[1:]))
else:
    raise ValueError(TAG)

d['ablation'][TAG] = res
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(d, open(OUT, 'w'), indent=1)
print(TAG, res, flush=True)
