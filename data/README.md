# Datasets

This folder holds the six synthetic datasets used in the paper. Each one is
stored twice, with identical contents: as a NumPy archive (`*.npz`) and as a
gzip-compressed CSV table (`csv/*.csv.gz`).

| Dataset | Stream length N | Seed | Used for |
|---|---|---|---|
| `wavetcn_N32` | 32 | 42 | main comparison |
| `wavetcn_N64` | 64 | 42 | main comparison |
| `wavetcn_N128` | 128 | 42 | main comparison, McNemar tests |
| `wavetcn_N256` | 256 | 42 | main comparison |
| `wavetcn_N512` | 512 | 42 | main comparison |
| `wavetcn_ablation_N128_seed7` | 128 | 7 | ablation and sensitivity study |

Every dataset has 4000 streams (2000 covert, 2000 overt), split 70/15/15 into
2800 training, 600 validation and 600 test streams. A stream is a window of N
inter-packet delays in seconds. The main README describes how the streams
are generated.

## NumPy files

Each `.npz` file contains `X` (float64, 4000 x N, delays in seconds), `y`
(int64, 0 = overt, 1 = covert), `idx_train`, `idx_val` and `idx_test`
(indices of the split, in the order used for training) and `seed`.

## CSV files

Each `csv/*.csv.gz` file has a header line and one row per stream:

| Column | Meaning |
|---|---|
| `stream_id` | row of `X` in the NumPy file (0 to 3999) |
| `split` | `train`, `val` or `test` |
| `label` | 1 = covert, 0 = overt |
| `ipd_001` to `ipd_N` | the N inter-packet delays in seconds |

Rows are grouped by split, and within a split they follow the order used for
training. Each delay is written with the shortest decimal form that reads
back as the identical float64 value, so the CSV and NumPy files hold exactly
the same numbers. In pandas, pass `float_precision='round_trip'` to read them
exactly. Spreadsheet programs keep only 15 significant digits.

## Checks

* `SHA256SUMS` lists the checksums of all twelve files. Run
  `sha256sum -c SHA256SUMS` in this folder to check a download.
* `python src/verify_datasets.py` regenerates every dataset from its seed,
  compares it with these files, and reproduces the deterministic baselines
  of the paper on them.
* `python src/generate_data.py` rewrites all files from the seeds.
