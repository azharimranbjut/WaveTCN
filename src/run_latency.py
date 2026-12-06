"""Per-window inference latency (batch size 1, one CPU thread, N=512).

Latency depends on the machine. The paper reports values measured on a single
core of a CPU-only cloud machine; expect different absolute numbers elsewhere.
"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

N = 512
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rerun.json')
d = json.load(open(OUT)) if os.path.exists(OUT) else {}
x = torch.randn(1, E.J_SCALES, N); xr = torch.randn(1, N)
models = {'WaveTCN': (E.WaveTCN(), x), 'LSTM': (E.LSTMNet(), xr),
          '1D-CNN': (E.CNN1D(), xr), 'LSTM-CNN': (E.LSTMCNN(), xr)}
lat = {}
for name, (m, inp) in models.items():
    m.eval()
    with torch.no_grad():
        for _ in range(5):                  # warm-up
            m(inp)
        t0 = time.perf_counter()
        for _ in range(50):
            m(inp)
        lat[name] = round((time.perf_counter() - t0) / 50 * 1000, 3)
xw = np.random.default_rng(0).gamma(4, E.MU / 4, size=(1, N))
t0 = time.perf_counter()
for _ in range(30):
    E.cwt_tensor(xw, E.J_SCALES, xw.mean(), xw.std())
lat['CWT_stage'] = round((time.perf_counter() - t0) / 30 * 1000, 3)
d['latency_ms'] = lat
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(d, open(OUT, 'w'), indent=1)
print(lat)
