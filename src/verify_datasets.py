"""Check that the shipped datasets are the ones used in the paper.

1. Regenerates every dataset from its seed and compares it bit for bit with
   the NumPy file in data/ (delays, labels and all three split indices).
2. If CSV copies exist in data/csv/ (src/generate_data.py writes them),
   checks that each holds exactly the same values, labels and splits as the
   matching NumPy file.
3. Retrains the deterministic baselines on the shipped files and compares
   their metrics with results/results.json: the six classical baselines on
   each main dataset, and the CWT-energy random forest of the ablation study
   on the ablation dataset. Matching metrics show that the shipped splits are
   the ones used in the paper.

Nothing in data/ is modified. Runs in a few minutes on a laptop CPU and needs
no GPU. Exits with status 1 if any check fails.
"""
import os, sys, json, warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E
from generate_data import datasets, read_csv

# Keep the report readable. These warnings do not affect the results: the
# SVM baseline uses SVC(probability=True), deprecated in scikit-learn 1.9,
# and the MLP baseline stops at max_iter=400 exactly as in the paper.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA = os.path.join(ROOT, 'data')
paper = json.load(open(os.path.join(ROOT, 'results', 'results.json')))
KEYS = ('X', 'y', 'idx_train', 'idx_val', 'idx_test')
ok = True


def check(passed, message):
    global ok
    ok &= bool(passed)
    print(f'  [{"ok" if passed else "FAILED"}] {message}', flush=True)


def classical_models():
    return [('SVM', SVC(kernel='linear', probability=True, random_state=0)),
            ('DT', DecisionTreeClassifier(min_samples_leaf=3, random_state=0)),
            ('KNN', KNeighborsClassifier(n_neighbors=3)), ('NB', GaussianNB()),
            ('MLP', MLPClassifier(hidden_layer_sizes=(50,), max_iter=400, random_state=0)),
            ('RF', RandomForestClassifier(n_estimators=200, random_state=0))]


for name, *regenerated, seed in datasets():
    print(name, flush=True)
    f = np.load(os.path.join(DATA, name + '.npz'))
    shipped = [f[k] for k in KEYS]
    check(all(np.array_equal(a, b) for a, b in zip(regenerated, shipped))
          and int(f['seed']) == seed,
          f'NumPy file identical to the data regenerated from seed {seed}')
    csv_path = os.path.join(DATA, 'csv', name + '.csv.gz')
    if os.path.exists(csv_path):
        csv_copy = read_csv(csv_path)
        check(all(np.array_equal(a, b) for a, b in zip(csv_copy, shipped)),
              'CSV copy holds exactly the same values, labels and splits')

    X, y, tr, va, te = shipped
    if name.startswith('wavetcn_N'):            # main datasets: classical baselines
        N = str(X.shape[1])
        Ftr, Fte = E.stat_features(X[tr]), E.stat_features(X[te])
        mf, sf = Ftr.mean(0), Ftr.std(0) + 1e-9
        Ftr, Fte = (Ftr - mf) / sf, (Fte - mf) / sf
        for model, clf in classical_models():
            clf.fit(Ftr, y[tr])
            m = E.metrics(y[te], clf.predict(Fte), clf.predict_proba(Fte)[:, 1])
            check(m == paper['per_length'][N][model], f'{model:4s} reproduces the paper: {m}')
    else:                                       # ablation dataset: CWT-energy random forest
        mu, sd = X[tr].mean(), X[tr].std()

        def energy(A):
            return E.cwt_tensor(A, 32, mu, sd).mean(axis=2)
        rf = RandomForestClassifier(200, random_state=0).fit(energy(X[tr]), y[tr])
        m = E.metrics(y[te], rf.predict(energy(X[te])), rf.predict_proba(energy(X[te]))[:, 1])
        check(m == paper['ablation']['cwt_rf'], f'CWT-energy RF reproduces the ablation result: {m}')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED', flush=True)
sys.exit(0 if ok else 1)
