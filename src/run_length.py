"""Run one stream length and merge its metrics into results/rerun.json.

Usage:
    python src/run_length.py <N> fast   # classical models, 1D-CNN, WaveTCN
    python src/run_length.py <N> slow   # LSTM and LSTM-CNN (8 epochs)
    python src/run_length.py <N> all    # everything in one process (used for N=128)

Each call starts a fresh process, so the data generator restarts from seed 42.
This mirrors how the published results were produced (see reproduce.sh).
"""
import sys, os, json
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from scipy import stats as sstats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

N = int(sys.argv[1])
PHASE = sys.argv[2] if len(sys.argv) > 2 else 'all'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rerun.json')
res_all = json.load(open(OUT)) if os.path.exists(OUT) else {}
for key in ('per_length', 'ks_var', 'params'):
    res_all.setdefault(key, {})

print(f'=== N={N} ({PHASE}) ===', flush=True)
X, y = E.gen_dataset(N)
(Xtr, ytr), (Xva, yva), (Xte, yte) = E.split(X, y)
vc = X[y == 1].var(axis=1); vb = X[y == 0].var(axis=1)
res_all['ks_var'][str(N)] = round(float(sstats.ks_2samp(vc, vb).statistic), 4)
res = {}

# classical baselines on eleven statistical features
Ftr, Fte = E.stat_features(Xtr), E.stat_features(Xte)
mu_f, sd_f = Ftr.mean(0), Ftr.std(0) + 1e-9
Ftr, Fte = (Ftr - mu_f) / sd_f, (Fte - mu_f) / sd_f
for name, clf in [('SVM', SVC(kernel='linear', probability=True, random_state=0)),
                  ('DT', DecisionTreeClassifier(min_samples_leaf=3, random_state=0)),
                  ('KNN', KNeighborsClassifier(n_neighbors=3)),
                  ('NB', GaussianNB()),
                  ('MLP', MLPClassifier(hidden_layer_sizes=(50,), max_iter=400, random_state=0)),
                  ('RF', RandomForestClassifier(n_estimators=200, random_state=0))]:
    clf.fit(Ftr, ytr)
    res[name] = E.metrics(yte, clf.predict(Fte), clf.predict_proba(Fte)[:, 1])
    print(name, res[name], flush=True)

# deep baselines on the standardized raw sequence
mu_x, sd_x = Xtr.mean(), Xtr.std()
Ztr, Zva, Zte = (E.zscore_rows(A, mu_x, sd_x) for A in (Xtr, Xva, Xte))
preds = {}
deep_list = [('1D-CNN', E.CNN1D)] if PHASE in ('fast', 'all') else []
if PHASE in ('slow', 'all'):
    deep_list += [('LSTM', E.LSTMNet), ('LSTM-CNN', E.LSTMCNN)]
for name, ctor in deep_list:
    torch.manual_seed(0)
    ep = 8 if 'LSTM' in name else 20
    mdl = E.train_torch(ctor(), Ztr, ytr, Zva, yva, epochs=ep)
    res[name], preds[name] = E.eval_torch(mdl, Zte, yte, Zva, yva)
    print(name, res[name], flush=True)

# WaveTCN on the CWT tensor
wt = None
if PHASE in ('fast', 'all'):
    Wtr, Wva, Wte = (E.cwt_tensor(A, E.J_SCALES, mu_x, sd_x) for A in (Xtr, Xva, Xte))
    torch.manual_seed(0)
    wt = E.train_torch(E.WaveTCN(), Wtr, ytr, Wva, yva, epochs=20)
    res['WaveTCN'], preds['WaveTCN'] = E.eval_torch(wt, Wte, yte, Wva, yva)
    print('WaveTCN', res['WaveTCN'], flush=True)

res_all['per_length'].setdefault(str(N), {}).update(res)

# extras at N=128: parameter counts, confusion matrix, McNemar tests
if N == 128 and all(k in preds for k in ['WaveTCN', 'LSTM', 'LSTM-CNN', '1D-CNN']):
    res_all['params'] = {'WaveTCN': E.count_params(wt), 'LSTM': E.count_params(E.LSTMNet()),
                         '1D-CNN': E.count_params(E.CNN1D()), 'LSTM-CNN': E.count_params(E.LSTMCNN())}
    res_all['yte_128'] = yte.tolist()
    res_all['cm_wavetcn_128'] = confusion_matrix(yte, preds['WaveTCN']).tolist()
    res_all['preds_128'] = {k: v.tolist() for k, v in preds.items()}
    res_all['mcnemar'] = {}
    for other in ['LSTM-CNN', 'LSTM', '1D-CNN']:
        a = preds['WaveTCN'] == yte; b = preds[other] == yte
        n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
        chi2 = (abs(n10 - n01) - 1) ** 2 / max(n10 + n01, 1)          # continuity corrected
        pval = 1 - sstats.chi2.cdf(chi2, 1)
        res_all['mcnemar'][other] = dict(n01=n01, n10=n10, chi2=round(chi2, 3), p=float(f'{pval:.4g}'))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res_all, open(OUT, 'w'), indent=1)
print(f'saved N={N} ({PHASE})', flush=True)
