"""Count scorer masks over lazy test datasets without constructing a model."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.algorithm.scoring import BrightnessSaturationMasking, ScoringFunction
from src.benchmarking.core import build_scorer
from src.benchmarking.run import _build_feel_dataset, _build_sitr_dataset
from src.data.faf_dataloaders import FafForceDataset

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "out" / "hist"


def count_histogram(
    batches: Iterable[dict[str, torch.Tensor]],
    scorer: ScoringFunction,
    *,
    patch_size: int,
) -> dict[int, int]:
    """Bin each backbone sequence's kept patches, excluding all extra tokens."""
    histogram: Counter[int] = Counter()
    # this could probably be handled more cleanly, but analogously to vit.py, Ruan et. al scorer uses the raw image, not background sub
    use_raw_sample = isinstance(scorer, BrightnessSaturationMasking)
    with torch.inference_mode():
        for batch in batches:
            sample = (
                batch["sample"]
                if use_raw_sample
                else batch.get("scoring_sample", batch["sample"])
            )
            reference = batch["reference"]
            if sample.ndim == 5:
                # FEEL A and B are independent backbone sequences in fixed order.
                sample = sample.flatten(0, 1)
                reference = reference.flatten(0, 1)
            mask = scorer(sample, reference, patch_size)
            histogram.update(mask.sum(dim=1).tolist())
    return dict(sorted(histogram.items()))


def run(config: DictConfig) -> dict[int, int]:
    """Score the configured test population and save its histogram and provenance."""
    if config.data.cache:
        raise ValueError("retained-token histograms require data.cache=false")
    task = str(config.task.name)
    selection = config.data.test
    if task == "feeling_of_success" and selection.split != "test":
        raise ValueError("FEEL exports require data.test.split=test")
    seed = int(config.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scorer = build_scorer(config)
    dataset_metadata: dict[str, Any] = {}

    if task == "feeling_of_success":
        root = Path(config.paths.feel_testset_root)
        dataset, source_ids = _build_feel_dataset(config, root)
        dataset_metadata = {
            "source_sample_ids": source_ids,
            "export_shards": sorted({record.h5_path.name for record in dataset.records}),
            "export_provenance_path": str(root / "README.md"),
            "export_provenance": (root / "README.md").read_text(),
            "view_order": ["gelsightA", "gelsightB"],
            "reference": "same-trial A/B before frames",
            "selection_semantics": "global slice of numerically ordered export shards/trials",
        }
    elif task == "force_faf":
        root = Path(config.paths.faf_dataset_root)
        dataset = FafForceDataset(
            root, labels_file=str(selection.split),
            sample_index_range=selection.sample_index_range, cache=False,
        )
        dataset_metadata = {
            "manifest": str(root / selection.split),
            "reference": "RGB 127 for tactile_nobg",
            "selection_semantics": "CSV row slice in the official test manifest",
        }
    elif task in ("object_sitr", "pose_sitr", "abs_pose"):
        root = Path(config.paths.dataset_root) / config.data.dataset_subdir / selection.split
        dataset = _build_sitr_dataset(config, root)
        dataset_metadata = {
            "reference": "sensor calibration/0000.png",
            "selection_semantics": (
                "numeric frame-stem range per sensor/class" if task == "object_sitr"
                else "numeric frame-stem range, then adjacent pairs within each trajectory"
                if config.data.paired_frames else "numeric frame-stem range per sensor/trajectory"
            ),
        }
    else:
        raise ValueError(f"unsupported retained-token histogram task: {task}")

    if not len(dataset):
        raise ValueError("no test examples remain after dataset selection")
    # Read one example for actual geometry; ordinary SITR/FAF retain native size.
    example = dataset[0]
    image_size = list(example["sample"].shape[-2:])
    patch_size = int(config.patch_size)
    loader = DataLoader(
        dataset, batch_size=int(config.loader.batch_size),
        num_workers=int(config.loader.num_workers), shuffle=False, drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )
    histogram = count_histogram(loader, scorer, patch_size=patch_size)
    views_per_example = 2 if task == "feeling_of_success" else 1
    metadata = {
        "config": OmegaConf.to_container(config, resolve=True),
        "seed": seed,
        "task": task,
        "scorer_variant": str(config.scorer.run_name),
        "scorer_method": scorer.method,
        "split_role": "test",
        "split": str(selection.split),
        "dataset_root": str(root),
        "task_examples": len(dataset),
        "counted_sequences": sum(histogram.values()),
        "views_per_example": views_per_example,
        "augmentation": False,
        "decoded_image_cache": False,
        "shuffle": False,
        "image_size": image_size,
        "patch_size": patch_size,
        "patch_count": (image_size[0] // patch_size) * (image_size[1] // patch_size),
        "scoring_input": (
            "sample"
            if isinstance(scorer, BrightnessSaturationMasking)
            or "scoring_sample" not in example
            else "scoring_sample"
        ),
        "count_unit": "retained patches per backbone sequence",
        "excluded_tokens": ["CLS", "rejected-patch summary", "batch padding"],
        "transformer_sequence_length": "1 + k + int(k < patch_count)",
        **dataset_metadata,
    }
    output_dir = Path(config.output_dir) if config.output_dir is not None else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{task}__{config.scorer.run_name}__patch{patch_size}__seed{seed}"
    output = output_dir / f"{stem}.json"
    output.write_text(json.dumps(histogram, indent=2) + "\n")
    output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {sum(histogram.values())} sequence counts from {len(dataset)} test examples to {output}")
    return histogram


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).resolve().parents[3] / "configs"),
    config_name="flops_histogram",
)
def main(config: DictConfig) -> None:
    """Collect histograms with ``python -m src.eval.flops.histogram``."""
    run(config)


if __name__ == "__main__":
    main()
