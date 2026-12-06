# WaveTCN

Code and data for the paper **"WaveTCN: Lightweight Wavelet-Guided Temporal
Convolutional Network for Detecting Cautious Covert Timing Channels in
Sequential Traffic"** (under review).

WaveTCN classifies windows of inter-packet delays (IPDs) as overt or covert.
A Morlet continuous wavelet transform turns each window into a time-scale
tensor, a squeeze-and-excitation gate reweights the scales, and four dilated
residual temporal convolution blocks with a dual-pooling head make the
decision. The model has 30,186 parameters and no recurrence.

## Contents

| Path | What it holds |
|---|---|
| `data/*.npz` | The six datasets used in the paper (NumPy format) |
| `data/csv/*.csv.gz` | The same six datasets as compressed CSV tables |
| `data/SHA256SUMS` | Checksums for checking downloads |
| `results/results.json` | All results reported in the paper |
| `results/rerun_2026-12-02.json` | An independent re-run of the code (see Reproducibility) |
| `src/experiments.py` | Dataset generator, models, training and evaluation |
| `src/generate_data.py` | Recreates the files in `data/` from their seeds |
| `src/verify_datasets.py` | Checks the shipped data against the generator and the paper |
| `src/run_length.py`, `run_recurrent.py`, `run_ablation.py`, `run_latency.py` | Experiment runners |
| `reproduce.sh` | Runs every experiment in the order used for the paper |
| `src/compare_results.py` | Compares a re-run with the published results |
| `src/make_figures.py` | Data figures 6 to 11 from `results/results.json` |
| `src/make_schematics.py` | Figures 1 to 5, drawn with code |
| `figures/` | The eleven figures of the paper (PNG) |
| `docs/FIGURES.md` | Which script draws each figure |
| `WaveTCN_Colab.ipynb` | Notebook that clones the repository and runs the checks |

## The benchmark

The datasets mirror the design of the cautious covert timing channel benchmark
of Al-Eidi et al. (*Cluster Computing* 27:1655-1665, 2024): five datasets with
stream lengths N = 32, 64, 128, 256 and 512, each with 4000 streams (half
covert), a mean legitimate inter-arrival time of mu = 0.664 s, and a delay
budget of D = 0.5 mu. Their real captures are not public, so **our streams are
synthetic**:

* baseline delays follow Gamma(k = 4, theta = mu/4);
* both classes carry Gaussian masking jitter with standard deviation D;
* a covert stream adds a sinusoidal modulation (amplitude 0.8 D, period 10, 14
  or 18 samples, random phase); a benign stream adds white noise of the same
  power instead;
* delays are made positive with an absolute value.

The two classes therefore match in mean and variance and differ in time-scale
structure. Each dataset uses a fresh generator with seed 42 and a 70/15/15
split (2800/600/600 streams). The ablation dataset (N = 128) uses seed 7.

### Loading a dataset

With NumPy:

```python
import numpy as np
d = np.load('data/wavetcn_N128.npz')
X, y = d['X'], d['y']                  # (4000, 128) delays in seconds, labels (1 = covert)
Xtr, ytr = X[d['idx_train']], y[d['idx_train']]
Xva, yva = X[d['idx_val']],   y[d['idx_val']]
Xte, yte = X[d['idx_test']],  y[d['idx_test']]
```

With pandas, from the CSV copy:

```python
import pandas as pd
df = pd.read_csv('data/csv/wavetcn_N128.csv.gz', float_precision='round_trip')
train = df[df['split'] == 'train']
Xtr = train.filter(like='ipd_').to_numpy()   # (2800, 128), identical to Xtr above
ytr = train['label'].to_numpy()
```

Each CSV row is one stream: `stream_id` (its row in `X`), `split` (`train`,
`val` or `test`), `label` (1 = covert) and the delays `ipd_001` to `ipd_N` in
seconds. The CSV files hold exactly the same numbers as the NumPy files, and
the rows of each split follow the order used for training. Keep
`float_precision='round_trip'`, or pandas may change the last digit of some
values. R, MATLAB and spreadsheet programs can read the tables after
decompression. `data/README.md` describes both formats.

Check downloads with `sha256sum -c SHA256SUMS` (run inside `data/`).

## Results reported in the paper (accuracy, %)

| N | WaveTCN | 1D-CNN | LSTM-CNN | LSTM | SVM | MLP | RF |
|---|---|---|---|---|---|---|---|
| 32  | **68.50** | 67.33 | 63.00 | 49.00 | 59.50 | 57.83 | 57.33 |
| 64  | **74.83** | 73.67 | 70.83 | 65.17 | 64.67 | 64.50 | 64.33 |
| 128 | **86.67** | 82.83 | 82.17 | 50.33 | 72.67 | 72.67 | 69.83 |
| 256 | **93.83** | 90.00 | 84.50 | n/c   | 78.50 | 78.67 | 76.17 |
| 512 | **98.33** | 97.17 | 85.00 | n/c   | 91.67 | 91.50 | 89.67 |

n/c: not completed. All runs used one CPU core. WaveTCN and the 1D-CNN were
trained for at most 20 epochs. The recurrent baselines were capped at 8 epochs
(N <= 128), and the LSTM-CNN at 6 (N = 256) and 7 (N = 512) epochs; the plain
LSTM was not trained at N >= 256. The recurrent results are therefore
conservative. Full metrics, McNemar tests, the ablation and latency values are
in `results/results.json`.

## Reproducibility

```bash
pip install -r requirements.txt   # or environment-tested.txt for the exact versions
python src/verify_datasets.py     # about a minute: data, CSV copies, deterministic baselines
bash reproduce.sh                 # hours on one CPU core: every experiment
python src/compare_results.py     # compares results/rerun.json with the paper
```

The notebook `WaveTCN_Colab.ipynb` runs the checks, a short experiment and the
figures in Google Colab:
[open it in Colab](https://colab.research.google.com/github/azharimranbjut/WaveTCN/blob/main/WaveTCN_Colab.ipynb).

`python src/generate_data.py` rewrites every file in `data/` from the seeds.
With the versions in `environment-tested.txt`, the rewritten files are byte
for byte identical to the shipped ones, so `SHA256SUMS` still matches. Other
library versions may compress the files differently, but the data inside stay
bit for bit the same.

We re-ran everything on 2 December 2026 with PyTorch 2.15.0, NumPy 2.5.3,
scikit-learn 1.9.1 and PyWavelets 1.10.0 (CPU, one thread):

* the datasets were regenerated bit for bit;
* all 30 classical-baseline results were identical;
* 25 of 28 deep-model and ablation results were identical, including every
  1D-CNN, LSTM and LSTM-CNN result and the whole ablation study;
* WaveTCN at N = 128, 256 and 512 gave 85.83%, 93.00% and 97.67% instead of
  86.67%, 93.83% and 98.33%. The original runs used an earlier PyTorch 2.x
  release, and the difference most likely comes from floating-point changes
  between versions. WaveTCN stayed the most accurate model at every length.

Keep `WAVETCN_THREADS=1` (the default) for the closest reproduction. GPU runs
will give slightly different deep-model numbers.

## Figures

All figures are produced by code in this repository: `src/make_figures.py`
plots figures 6 to 11 from the results file, and `src/make_schematics.py`
draws figures 1 to 5 (figures 2 and 3 use streams from the benchmark itself).

## Citation

Please cite the paper once it is published. Until then:

```bibtex
@misc{wavetcn2026,
  title  = {WaveTCN: Lightweight Wavelet-Guided Temporal Convolutional Network for
            Detecting Cautious Covert Timing Channels in Sequential Traffic},
  author = {Fayyaz, Asim Ali and Kefayat, Kashif and Alshammari, Ahmad and
            Fotouhi, Hossein and Imran, Azhar},
  year   = {2026},
  note   = {Manuscript under review. Code and data:
            https://github.com/azharimranbjut/WaveTCN}
}
```

## License

MIT (see `LICENSE`).
