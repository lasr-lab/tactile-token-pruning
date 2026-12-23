# Running Paper Experiments

See the root [README.md](../../README.md) for environment setup.

## Submitting experiments on HPC

```bash
scripts/slurm/submit.sh <train|test|train_test|drop_in> <task-config> <scorer-config> \
  [Hydra overrides...]
```

- Task configs (`configs/task/`): `object_sitr|abs_pose|feeling_of_success|force_faf`
- Scorer configs (`configs/scorer/`): `brightness_saturation|dense|fixed_threshold|otsu|otsu_beta|random`
- Hydra overrides example: `model.name=vit_small_patch16_224`

The launcher accepts one task and scorer and submits 3 seeds per configuration by default (see `scripts/slurm/_profiles.sh`):

```bash
scripts/slurm/submit.sh train_test object_sitr otsu    # 3 runs (3 seeds)
scripts/slurm/submit.sh train_test object_sitr random  # 18 runs (6 retention rates × 3 seeds)
```

## Experiment 1: Pareto Plot (`pareto.ipynb`)

Retained tokens vs. task performance across all four ViT sizes (`ViT-T`, `ViT-S`, `ViT-B`, `ViT-L`).

```bash
tasks=(object_sitr feeling_of_success force_faf abs_pose)
models=(vit_tiny_patch16_224 vit_small_patch16_224 vit_base_patch16_224 vit_large_patch16_224)
scorers=(dense otsu otsu_beta random fixed_threshold brightness_saturation)

for model in "${models[@]}"; do
  for task in "${tasks[@]}"; do
    for scorer in "${scorers[@]}"; do
      scripts/slurm/submit.sh train_test "$task" "$scorer" model.name="$model"
    done
  done
done
```

## Experiment 2: Drop-in (`dropin.ipynb`)

Requires the `dense` and `otsu` checkpoints from Experiment 1.
Drop-in loads each densely trained checkpoint and applies Otsu TTP at test time without retraining, across all four ViT sizes.

```bash
tasks=(object_sitr feeling_of_success force_faf abs_pose)
models=(vit_tiny_patch16_224 vit_small_patch16_224 vit_base_patch16_224 vit_large_patch16_224)

for model in "${models[@]}"; do
  for task in "${tasks[@]}"; do
    scripts/slurm/submit.sh drop_in "$task" otsu model.name="$model"
  done
done
```

## Experiment 3: Latency Measurements (`latency.ipynb`)

Compares `dense`, `otsu`, `otsu_beta`, and `tome` across `ViT-S`, `ViT-B`, and `ViT-L`. `dense`, `otsu`, and `otsu_beta` checkpoints are reused from Experiment 1.

Train the ToMe baselines using the calibrated model- and task-specific `r` values from `src/utils/tome_calib/out/<model>__tome_r.json` (also frozen in `configs/benchmark_suite/tome2.yaml`):

| Model | `object_sitr` | `feeling_of_success` | `force_faf` | `abs_pose` |
|---|---|---|---|---|
| `vit_small_patch16_224` | 6, 16, 37, 98 | 6, 16, 31, 98 | 10, 25, 68, 150 | 6, 16, 92, 98 |
| `vit_base_patch16_224` | 6, 16, 36, 98 | 6, 16, 31, 98 | 10, 25, 64, 150 | 6, 16, 86, 98 |
| `vit_large_patch16_224` | 3, 8, 18, 42, 98 | 3, 8, 15, 42, 98 | 5, 12, 30, 67, 150 | 3, 8, 34, 42, 98 |

Submit each `(model, task, r)` combination with:

```bash
scripts/slurm/submit.sh train_test "$task" dense \
  +study=tome model.name="$model" tome.r="$r"
```

Then run batch-1 latency benchmarking on the Jetson across the `default`, `beta`, and `tome2` suites:

```bash
for suite in default beta tome2; do
  python -m src.benchmarking.run_serial \
    --suite "$suite" \
    --tasks object_sitr,feeling_of_success,force_faf,abs_pose
done
```

## Experiment 4: AnyTouch (`replearn.ipynb`)

The encoder stays frozen; only the linear probe is trained.

```bash
tasks=(object_sitr feeling_of_success force_faf abs_pose)
for task in "${tasks[@]}"; do
  for scorer in dense otsu; do
    scripts/slurm/submit.sh train_test "$task" "$scorer" experiment=anytouch
  done
done
```

## Ablations / Appendix

### Positional Encoding Ablation (`pos_enc_ablation.ipynb`)

Compares the pretrained runs with positional embeddings from Experiment 1 against runs without positional embeddings (`+study=pos_enc_ablation`) across all four ViT sizes for `dense`, `otsu`, and `otsu_beta`.

```bash
tasks=(object_sitr feeling_of_success force_faf abs_pose)
models=(vit_tiny_patch16_224 vit_small_patch16_224 vit_base_patch16_224 vit_large_patch16_224)

for model in "${models[@]}"; do
  for task in "${tasks[@]}"; do
    for scorer in dense otsu otsu_beta; do
      scripts/slurm/submit.sh train_test "$task" "$scorer" \
        +study=pos_enc_ablation model.name="$model"
    done
  done
done
```
