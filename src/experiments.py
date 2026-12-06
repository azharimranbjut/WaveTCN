"""
WaveTCN core module: dataset generator, models, training and evaluation.

This is the exact code that produced the results reported in the paper.
Only the module header and the thread setting differ from the original file;
every function that touches data or weights is unchanged, so that re-running
the protocol in reproduce.sh regenerates the published numbers.

Benchmark design (mirrors Al-Eidi et al., Cluster Computing 27:1655-1665, 2024):
five datasets with stream lengths 32, 64, 128, 256 and 512; 4000 streams each,
half covert; mean legitimate inter-arrival time mu = 0.664 s; delay budget
D = 0.5*mu. The streams themselves are synthetic (see gen_dataset).
"""
import json, math, time, os
import numpy as np
import pywt
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from scipy import stats as sstats

# The paper's runs used a single CPU thread. Keep this at 1 for exact
# reproduction; other values change floating-point summation order.
torch.set_num_threads(int(os.environ.get('WAVETCN_THREADS', '1')))
RNG = np.random.default_rng(42)
torch.manual_seed(42)

MU = 0.664          # mean benign IPD (s), matches Al-Eidi et al. 2024
DELAY = 0.5 * MU    # covert encoding delay
LENGTHS = [32, 64, 128, 256, 512]
N_STREAMS = 4000    # per length, 50/50
J_SCALES = 32
RESULTS = {}

# ----------------------------------------------------------------------------
# Dataset generation: cautious covert timing channel (CCTC)
# ----------------------------------------------------------------------------
def gen_dataset(N, n_streams=N_STREAMS, rng=RNG):
    """Cautious/model-based covert timing channel with MATCHED MARGINALS.
    Benign and covert streams share the same Gamma(k=4, mean=MU) baseline and
    an identical broadband masking-jitter budget, so first- and second-order
    statistics (mean, variance, entropy) are made statistically close. The only
    discriminative difference is time-scale STRUCTURE: covert streams carry a
    narrowband sinusoidal encoding (period in {10,14,18}); benign streams carry
    an equal-RMS broadband perturbation instead. This is the regime in which
    moment-based tests are engineered to fail and a time-scale detector wins.
    """
    half = n_streams // 2
    A = 0.8 * DELAY                 # covert encoding amplitude
    JIT = 1.0 * DELAY               # broadband masking jitter (both classes)
    extra = A / math.sqrt(2.0)      # benign broadband term, equal RMS to sinusoid
    y = np.zeros(n_streams, dtype=np.int64); y[half:] = 1
    X = rng.gamma(4.0, MU / 4.0, size=(n_streams, N))
    t = np.arange(N)
    for i in range(n_streams):
        base = rng.normal(0, JIT, size=N)
        if y[i] == 1:
            period = rng.choice([10, 14, 18])
            phase = rng.uniform(0, 2 * math.pi)
            mod = A * np.sin(2 * math.pi * t / period + phase) + base
        else:
            mod = rng.normal(0, extra, size=N) + base
        X[i] = np.abs(X[i] + mod)
    perm = rng.permutation(n_streams)
    return X[perm], y[perm]

def split(X, y, rng=RNG):
    n = len(y); idx = rng.permutation(n)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])

# ----------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------
def cwt_tensor(X, J=J_SCALES, mu=None, sd=None):
    """Morlet CWT -> (n, J, N) magnitude tensor.
    Input normalized with dataset-level (training) statistics."""
    if mu is None: mu, sd = X.mean(), X.std()
    scales = np.geomspace(1, X.shape[1] / 2, J)
    out = np.empty((X.shape[0], J, X.shape[1]), dtype=np.float32)
    for i in range(X.shape[0]):
        x = (X[i] - mu) / (sd + 1e-8)
        c, _ = pywt.cwt(x, scales, 'morl')
        out[i] = np.abs(c).astype(np.float32)
    return np.log1p(out)

def stat_features(X):
    """Hand-crafted statistical features for classical baselines."""
    eps = 1e-9
    def entropy(row):
        h, _ = np.histogram(row, bins=16, density=False)
        p = h / (h.sum() + eps); p = p[p > 0]
        return -(p * np.log2(p)).sum()
    feats = []
    for row in X:
        d = np.diff(row)
        feats.append([row.mean(), row.std(), row.var(), sstats.skew(row),
                      sstats.kurtosis(row), np.median(row),
                      row.max() - row.min(), entropy(row),
                      d.std(), np.abs(d).mean(),
                      row.std() / (row.mean() + eps)])
    return np.asarray(feats)

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, residual=True):
        super().__init__()
        pad = (k - 1) * d
        self.pad = pad
        self.c1 = nn.Conv1d(cin, cout, k, dilation=d)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=d)
        self.bn1, self.bn2 = nn.BatchNorm1d(cout), nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(0.2)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None
        self.residual = residual
    def forward(self, x):
        y = nn.functional.pad(x, (self.pad, 0))
        y = self.drop(torch.relu(self.bn1(self.c1(y))))
        y = nn.functional.pad(y, (self.pad, 0))
        y = self.drop(torch.relu(self.bn2(self.c2(y))))
        if not self.residual:
            return y
        r = x if self.down is None else self.down(x)
        return torch.relu(y + r)

class WaveTCN(nn.Module):
    """TCN over the multi-channel CWT time-scale representation, with a
    squeeze-and-excitation style scale-attention gate and dual pooling head."""
    def __init__(self, in_ch=J_SCALES, ch=32, k=3, L=4, residual=True, se=True):
        super().__init__()
        self.se = se
        if se:
            self.gate = nn.Sequential(nn.Linear(in_ch, in_ch // 4), nn.ReLU(),
                                      nn.Linear(in_ch // 4, in_ch), nn.Sigmoid())
        blocks, c = [], in_ch
        for l in range(L):
            blocks.append(TCNBlock(c, ch, k, 2 ** l, residual)); c = ch
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(2 * ch, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 2))
    def forward(self, x):                    # x: (B, J, N)
        if self.se:
            g = self.gate(x.mean(dim=2))     # (B, J)
            x = x * g.unsqueeze(-1)
        h = self.tcn(x)
        z = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=1)
        return self.head(z)

class LSTMNet(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.lstm = nn.LSTM(1, hid, num_layers=2, batch_first=True, dropout=0.5)
        self.fc = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 2))
    def forward(self, x):                    # (B, N)
        o, _ = self.lstm(x.unsqueeze(-1))
        return self.fc(o[:, -1])

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(32, 2))
    def forward(self, x):
        return self.fc(self.net(x.unsqueeze(1)))

class LSTMCNN(nn.Module):
    """LSTM followed by CNN (best model of Al-Eidi et al. 2024)."""
    def __init__(self, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hid, num_layers=2, batch_first=True, dropout=0.4)
        self.conv = nn.Sequential(nn.Conv1d(hid, 32, 5, padding=2), nn.ReLU(),
                                  nn.MaxPool1d(4), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(32, 2))
    def forward(self, x):
        o, _ = self.lstm(x.unsqueeze(-1))
        return self.fc(self.conv(o.transpose(1, 2)))

# ----------------------------------------------------------------------------
# Training / evaluation helpers
# ----------------------------------------------------------------------------
def zscore_rows(X, mu=None, sd=None):
    if mu is None: mu, sd = X.mean(), X.std()
    return ((X - mu) / (sd + 1e-8)).astype(np.float32)

def train_torch(model, Xtr, ytr, Xva, yva, epochs=20, bs=128, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva); yva_t = torch.from_numpy(yva)
    best, best_state, patience = -1.0, None, 0
    n = len(ytr); min_epochs = 6
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(model(Xva_t), 1)[:, 1].numpy()
        # select by validation AUC (robust to one-class collapse)
        score = roc_auc_score(yva, prob)
        if score > best:
            best, best_state, patience = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        elif ep >= min_epochs:
            patience += 1
            if patience >= 4: break
    if best_state: model.load_state_dict(best_state)
    return model

def eval_torch(model, Xte, yte, Xva=None, yva=None):
    model.eval()
    thr = 0.5
    if Xva is not None:
        with torch.no_grad():
            pv = torch.softmax(model(torch.from_numpy(Xva)), 1)[:, 1].numpy()
        # choose threshold maximizing validation balanced accuracy
        best, bthr = -1, 0.5
        for t in np.linspace(0.15, 0.85, 71):
            pr = (pv >= t).astype(int)
            tp = ((pr == 1) & (yva == 1)).sum(); tn = ((pr == 0) & (yva == 0)).sum()
            bal = 0.5 * (tp / max((yva == 1).sum(), 1) + tn / max((yva == 0).sum(), 1))
            if bal > best: best, bthr = bal, t
        thr = bthr
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Xte)), 1)[:, 1].numpy()
    pred = (prob >= thr).astype(int)
    return metrics(yte, pred, prob), pred

def metrics(y, pred, prob=None):
    m = dict(acc=100 * accuracy_score(y, pred),
             prec=100 * precision_score(y, pred),
             rec=100 * recall_score(y, pred),
             f1=100 * f1_score(y, pred))
    if prob is not None:
        m['auc'] = 100 * roc_auc_score(y, prob)
    return {k: round(v, 2) for k, v in m.items()}

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

