#!/usr/bin/env bash
# Re-run every experiment of the paper in the same per-process order that
# produced the published numbers. Results go to results/rerun.json and can be
# compared with results/results.json using src/compare_results.py.
#
# Use a CPU with one PyTorch thread (the default in src/experiments.py).
# GPU runs and other library versions give slightly different deep-model
# numbers. Expect several hours on a single core; the recurrent baselines
# dominate the run time.
set -euo pipefail
cd "$(dirname "$0")"
rm -f results/rerun.json

# Main comparison: one fresh process per call (generator restarts at seed 42)
python src/run_length.py 32  fast
python src/run_length.py 32  slow
python src/run_length.py 64  fast
python src/run_length.py 64  slow
python src/run_length.py 128 all     # also writes McNemar tests and confusion matrix
python src/run_length.py 256 fast
python src/run_recurrent.py 256 LSTM-CNN 6
python src/run_length.py 512 fast
python src/run_recurrent.py 512 LSTM-CNN 7
# The plain LSTM was not trained at N=256 and N=512 in the paper (n/c).

# Ablation and sensitivity (independent dataset, seed 7), one process per tag
for tag in full no_se no_res no_cwt cwt_rf J8 J16 L2 L3 L6; do
  python src/run_ablation.py "$tag"
done

# Latency (machine dependent)
python src/run_latency.py

python src/compare_results.py
