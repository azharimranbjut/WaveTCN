# Results

`results.json` holds every number reported in the paper:

* `per_length[N][model]`: accuracy, precision, recall, F1 and AUC (%) on the
  600-stream test split, for N in {32, 64, 128, 256, 512};
  `{"acc": null}` marks a run that was not completed (plain LSTM, N >= 256);
* `ks_var`: Kolmogorov-Smirnov statistic between the per-stream variances of
  the two classes;
* `mcnemar`, `cm_wavetcn_128`, `preds_128`, `yte_128`: paired tests, the
  confusion matrix and the test-set predictions at N = 128;
* `ablation`: the ablation and sensitivity runs (N = 128, seed 7);
* `params`, `latency_ms`: model sizes and single-core CPU latency (N = 512).

`rerun_2026-12-02.json` records an independent re-run with newer library
versions and lists exactly which results were identical and which differed.
