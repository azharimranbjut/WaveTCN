"""Train one recurrent baseline with an explicit epoch budget.

Usage:
    python src/run_recurrent.py <N> <LSTM|LSTM-CNN> <epochs>

The published LSTM-CNN results at N=256 and N=512 used 6 and 7 epochs on a
single CPU core. Training of the plain LSTM at N>=256 was not completed in the
published study; you can run it here with any budget, but such results are not
part of the paper.
"""
import sys, os, json
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

N = int(sys.argv[1]); MODEL = sys.argv[2]; EP = int(sys.argv[3])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rerun.json')
d = json.load(open(OUT)) if os.path.exists(OUT) else {'per_length': {}}
X, y = E.gen_dataset(N)
(Xtr, ytr), (Xva, yva), (Xte, yte) = E.split(X, y)
mu, sd = Xtr.mean(), Xtr.std()
Ztr, Zva, Zte = (E.zscore_rows(A, mu, sd) for A in (Xtr, Xva, Xte))
ctor = {'LSTM': E.LSTMNet, 'LSTM-CNN': E.LSTMCNN}[MODEL]
torch.manual_seed(0)
m = E.train_torch(ctor(), Ztr, ytr, Zva, yva, epochs=EP)
res, _ = E.eval_torch(m, Zte, yte, Zva, yva)
d['per_length'].setdefault(str(N), {})[MODEL] = res
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(d, open(OUT, 'w'), indent=1)
print(N, MODEL, EP, res, flush=True)
