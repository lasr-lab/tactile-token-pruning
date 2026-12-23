# Calibration Utilities

These utilities calibrate hyperparameters (fixed thresholds, `beta`, and ToMe `r`) so that all pruning and merging methods are evaluated at comparable budgets.

## Threshold/beta calibration

Ideally, we would trace the full Pareto curve by evaluating the fixed threshold,
`otsu_beta`, and percentage-based baselines across a dense grid of hyperparameter
values. With finite compute, we instead evaluate a small set of representative
pruning budgets (99%, 95%, 90%, the task's Otsu rate, 50%, and 20%).

To make the methods land at the same token budgets on the test split, we calibrate
the fixed thresholds and `beta` values on the unlabeled test images. This only
reads patch scores to match token counts and never uses labels or model outputs.

```bash
python -m src.utils.fixed_threshold force_faf \
  --output-dir outputs/fixed_threshold/force_faf --threads 4
python -m src.utils.otsu_beta object_sitr \
  --output-dir src/utils/otsu_beta/out/object_sitr --threads 4
```

Both scripts accept normal Hydra overrides (dataset paths, split, model, loader
settings). The dataset needs to be available locally at the configured path.

## ToMe r calibration

For computing the amount of FLOPs of a model we do not need the actual dataset locally.
For Dense and ToMe models, this is trivial anyway because we can just feed them the static image shape.
For TTP, the retained tokens is dependent on the image, therefore the GFLOPs depend on the dataset.
Therefore, we calculate the histograms (see appendix of the paper) for the datasets (with `src/eval/flops/histogram.py`; outputs in `src/eval/flops/out/hist`).
Histograms are then used by `src/eval/flops/compute.py` to compute FLOPs in `src/eval/flops/out/flops`.

ToMe calibration finds the integer `r` for each pruning budget whose forward FLOPs
are closest to the target. Since it only needs the image shapes and synthetic
inputs, no dataset is required.

```bash
python -m src.utils.tome_calib
```

Budgets are configured in `configs/tome_calib.yaml`, and results are written to
`src/utils/tome_calib/out/<model>__tome_r.json` (also copied into
`configs/benchmark_suite/tome2.yaml`).
