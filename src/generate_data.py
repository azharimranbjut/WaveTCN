"""Write the benchmark datasets used in the paper to data/.

Run:  python src/generate_data.py

For each of the six datasets this writes
  data/<name>.npz          NumPy archive with the exact arrays used in the paper
  data/csv/<name>.csv.gz   the same data as a gzip-compressed CSV table
and finally data/SHA256SUMS with the checksums of all written files.

NumPy archive contents:
  X          float64 array (4000, N) of inter-packet delays in seconds
  y          int64 labels (0 = overt/benign, 1 = covert)
  idx_train, idx_val, idx_test   indices of the 70/15/15 split (2800/600/600)
  seed       generator seed

CSV layout (one header line, then one row per stream):
  stream_id, split, label, ipd_001, ..., ipd_<N>
stream_id is the row of X, split is train, val or test, and label is y. Rows
are grouped by split, and within each split they follow the shuffled order
used for training (the order of idx_train, idx_val and idx_test). Each delay
is written with the shortest decimal form that reads back as the identical
float64 value, so the CSV and NumPy files hold exactly the same numbers.

Main datasets: one fresh generator with seed 42 per stream length.
Ablation dataset: N=128 with seed 7 (a fresh seed-7 generator is also used
for its split, exactly as in run_ablation.py).
"""
import os, sys, gzip, hashlib, io
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
SPLITS = ('train', 'val', 'test')


def split_idx(n, rng):
    """Same permutation as experiments.split, returned as indices."""
    idx = rng.permutation(n)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def datasets():
    """Regenerate the six datasets.

    Yields (name, X, y, idx_train, idx_val, idx_test, seed).
    """
    for N in E.LENGTHS:
        rng = np.random.default_rng(42)
        X, y = E.gen_dataset(N, rng=rng)
        yield (f'wavetcn_N{N}', X, y, *split_idx(len(y), rng), 42)
    X, y = E.gen_dataset(128, rng=np.random.default_rng(7))
    yield ('wavetcn_ablation_N128_seed7', X, y,
           *split_idx(len(y), np.random.default_rng(7)), 7)


def write_csv(path, X, y, idx_train, idx_val, idx_test):
    """Write one dataset as a gzip-compressed CSV table.

    The gzip header carries no file name or time stamp, so the output does
    not depend on when or where the file is written.
    """
    N = X.shape[1]
    header = ['stream_id', 'split', 'label'] + [f'ipd_{k:03d}' for k in range(1, N + 1)]
    with open(path, 'wb') as raw, \
            gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='ascii', newline='\n') as f:
        f.write(','.join(header) + '\n')
        for split, idx in zip(SPLITS, (idx_train, idx_val, idx_test)):
            for i in idx:
                # repr() gives the shortest string that round-trips to the same float64
                f.write(f'{int(i)},{split},{int(y[i])},'
                        + ','.join(map(repr, X[i].tolist())) + '\n')


def read_csv(path):
    """Read a CSV copy back into (X, y, idx_train, idx_val, idx_test)."""
    ids, splits, labels, rows = [], [], [], []
    with gzip.open(path, 'rt', encoding='ascii', newline='') as f:
        next(f)                                              # header
        for line in f:
            parts = line.rstrip('\n').split(',')
            ids.append(int(parts[0])); splits.append(parts[1]); labels.append(int(parts[2]))
            rows.append([float(v) for v in parts[3:]])
    ids, splits = np.array(ids), np.array(splits)
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError(f'{path}: stream_id is not a permutation of 0..{len(ids) - 1}')
    X = np.empty((len(ids), len(rows[0]))); X[ids] = np.array(rows)
    y = np.empty(len(ids), dtype=np.int64); y[ids] = labels
    return (X, y, *(ids[splits == s] for s in SPLITS))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_checksums():
    names = sorted(n for n in os.listdir(DATA) if n.endswith('.npz'))
    if os.path.isdir(os.path.join(DATA, 'csv')):
        names += sorted('csv/' + n for n in os.listdir(os.path.join(DATA, 'csv'))
                        if n.endswith('.csv.gz'))
    with open(os.path.join(DATA, 'SHA256SUMS'), 'w', newline='\n') as f:
        for name in names:
            f.write(f'{sha256(os.path.join(DATA, name))}  {name}\n')


def main():
    os.makedirs(os.path.join(DATA, 'csv'), exist_ok=True)
    for name, X, y, tr, va, te, seed in datasets():
        np.savez_compressed(os.path.join(DATA, name + '.npz'), X=X, y=y,
                            idx_train=tr, idx_val=va, idx_test=te, seed=np.int64(seed))
        write_csv(os.path.join(DATA, 'csv', name + '.csv.gz'), X, y, tr, va, te)
        print('wrote', name, X.shape, flush=True)
    write_checksums()
    print('checksums written to data/SHA256SUMS', flush=True)


if __name__ == '__main__':
    main()
