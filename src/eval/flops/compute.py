"""Profile complete tactile ViT forwards and weight them by saved patch counts."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hydra
import timm
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.flop_counter import FlopCounterMode

from src.algorithm.scoring import KeepAll, ScoringFunction
from src.algorithm.tome import apply_tome_patch
from src.benchmarking.models import SequentialFeelingOfSuccessClassifier
from src.model.vit import create_tactile_pruned_vit

DEFAULT_INPUT_DIR = Path(__file__).parent / "out" / "hist"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "out" / "flops"


class RetainedCountScorer(ScoringFunction):
    """Select exactly k row-major patches, leaving all token handling to TTP."""

    def __init__(self, kept_patches: int) -> None:
        super().__init__("synthetic_retained_count", threshold=0)
        self.kept_patches = kept_patches

    def __call__(
        self, sample: torch.Tensor, reference: torch.Tensor, patch_size: int,
    ) -> torch.Tensor:
        height, width = sample.shape[-2:]
        patches = (height // patch_size) * (width // patch_size)
        return (torch.arange(patches, device=sample.device) < self.kept_patches).expand(
            sample.shape[0], -1,
        )


def load_histogram(config: DictConfig) -> tuple[dict[int, int], dict[str, Any], Path]:
    """Validate histogram identity, selection, geometry, and population counts."""
    stem = f"{config.task.name}__{config.scorer.run_name}__patch{config.patch_size}__seed{config.seed}"
    path = Path(config.input_path) if config.input_path is not None else DEFAULT_INPUT_DIR / f"{stem}.json"
    histogram = {int(k): frequency for k, frequency in json.loads(path.read_text()).items()}
    metadata = json.loads(path.with_suffix(".metadata.json").read_text())
    source_config = metadata["config"]
    resolved = OmegaConf.to_container(config, resolve=True)
    for key, expected in (
        ("task", config.task.name), ("seed", config.seed),
        ("patch_size", config.patch_size), ("scorer_variant", config.scorer.run_name),
    ):
        if metadata[key] != expected:
            raise ValueError(f"source histogram {key} does not match configuration")
    for key in ("seed", "patch_size", "scorer"):
        if source_config[key] != resolved[key]:
            raise ValueError(f"source histogram config.{key} does not match configuration")
    for key in ("name", "task_type", "output_dim"):
        if source_config["task"][key] != resolved["task"][key]:
            raise ValueError(f"source histogram task.{key} does not match configuration")
    # Paths, caching, training augmentation, and train/validation selections do
    # not change this saved test population. Actual image geometry is recorded
    # separately because native images can differ from nominal data.img_size.
    for key in (
        "dataset_type", "dataset_subdir", "sensor_ids", "class_ids", "location_dims",
        "paired_frames", "in_chans", "img_size", "split_file", "test",
    ):
        if source_config["data"].get(key) != resolved["data"].get(key):
            raise ValueError(f"source histogram data.{key} does not match configuration")
    task = metadata["task"]
    if task not in ("object_sitr", "pose_sitr", "abs_pose", "force_faf", "feeling_of_success"):
        raise ValueError(f"unsupported FLOP calculation task: {task}")
    views = 2 if task == "feeling_of_success" else 1
    height, width = metadata["image_size"]
    patch_size = metadata["patch_size"]
    patches = (height // patch_size) * (width // patch_size)
    if height % patch_size or width % patch_size or patches != metadata["patch_count"]:
        raise ValueError("source histogram image/patch geometry is inconsistent")
    if (
        not histogram
        or any(k < 0 or k > patches or type(n) is not int or n <= 0 for k, n in histogram.items())
        or sum(histogram.values()) != metadata["counted_sequences"]
        or metadata["counted_sequences"] != metadata["task_examples"] * views
        or metadata["views_per_example"] != views
    ):
        raise ValueError("source histogram bins/population do not match metadata")
    if (
        metadata["split_role"] != "test"
        or metadata["split"] != config.data.test.split
        or metadata["augmentation"]
        or metadata["count_unit"] != "retained patches per backbone sequence"
        or metadata["excluded_tokens"] != ["CLS", "rejected-patch summary", "batch padding"]
        or metadata["transformer_sequence_length"] != "1 + k + int(k < patch_count)"
    ):
        raise ValueError("source histogram split or token-count semantics are incompatible")
    return dict(sorted(histogram.items())), metadata, path


class FullForwardProfiler:
    """Reuse offline CPU models for plain and ToMe batch-one task predictions."""

    def __init__(self, config: DictConfig, metadata: dict[str, Any]) -> None:
        source = metadata["config"]
        image_size = tuple(metadata["image_size"])
        channels = int(source["data"]["in_chans"])
        outputs = int(source["task"]["output_dim"])
        self.is_feel = metadata["task"] == "feeling_of_success"
        self.patch_count = int(metadata["patch_count"])
        self.scorer = RetainedCountScorer(self.patch_count)
        self.models: dict[bool, torch.nn.Module] = {}
        for tome_enabled in (False, True):
            backbone = create_tactile_pruned_vit(
                str(config.model.name),
                KeepAll() if tome_enabled else self.scorer,
                pretrained=False,
                img_size=image_size, in_chans=channels,
                num_classes=0 if self.is_feel else outputs,
            )
            if backbone.patch_embed.patch_size != (metadata["patch_size"],) * 2:
                raise ValueError("model patch_size does not match the source histogram")
            if backbone.num_prefix_tokens != 1:
                raise ValueError("histogram FLOPs require one CLS prefix token")
            if tome_enabled:
                apply_tome_patch(backbone)
            for block in backbone.blocks:
                block.attn.fused_attn = False
            model = SequentialFeelingOfSuccessClassifier(backbone) if self.is_feel else backbone
            self.models[tome_enabled] = model.cpu().float().eval()
        view_shape = (1, 2) if self.is_feel else (1,)
        self.sample = torch.zeros(*view_shape, channels, *image_size)
        self.reference = torch.zeros(*view_shape, 3, *image_size)
        self.model_metadata = {
            "name": str(config.model.name), "pretrained": False, "checkpoint": None,
            "device": "cpu", "dtype": "float32", "image_size": list(image_size),
            "patch_size": metadata["patch_size"], "patch_count": metadata["patch_count"],
            "in_chans": channels, "output_dim": outputs,
            "embed_dim": backbone.num_features, "depth": len(backbone.blocks),
            "num_heads": backbone.blocks[0].attn.num_heads,
            "mlp_hidden_dim": backbone.blocks[0].mlp.fc1.out_features,
            "views_per_prediction": metadata["views_per_example"],
        }

    def __call__(self, kept_patches: int, tome_r: int | None) -> int:
        """Count registered FLOPs for one full prediction (both equal-k FEEL views)."""
        if tome_r is not None and kept_patches != self.patch_count:
            raise ValueError("ToMe profiling only supports dense inputs (kept_patches == patch_count)")
        self.scorer.kept_patches = kept_patches
        model = self.models[tome_r is not None]
        if tome_r is not None:
            backbone = model.backbone if self.is_feel else model
            backbone.r = tome_r
        with torch.inference_mode(), FlopCounterMode(display=False) as counter:
            model(self.sample, reference=self.reference)
        return int(counter.get_total_flops())


def calculate_cases(
    histogram: dict[int, int], patch_count: int,
    profile: Callable[[int, int | None], int],
) -> dict[str, Any]:
    """Average complete-prediction costs exactly over frequencies, caching overlaps."""
    lookup: dict[str, dict[str, int]] = {}
    cases: dict[str, dict[str, Any]] = {}
    for name, pruned in (("dense", False), ("ttp", True)):
        costs = lookup.setdefault("tome_disabled", {})
        counts = histogram if pruned else {patch_count: 1}
        for k in counts:
            if str(k) not in costs:
                costs[str(k)] = profile(k, None)
        mean = sum(frequency * costs[str(k)] for k, frequency in counts.items()) / sum(counts.values())
        cases[name] = {
            "ttp_enabled": pruned, "tome_enabled": False, "tome_r": None,
            "mean_flops_per_prediction": mean, "mean_gflops_per_prediction": mean / 1e9,
            "dense_relative_fraction": mean / cases["dense"]["mean_flops_per_prediction"] if cases else 1.0,
        }
    return {"cases": cases, "lookup": lookup}


def run(config: DictConfig) -> dict[str, Any]:
    """Save registered-op FLOP comparisons without loading images or weights."""
    histogram, metadata, path = load_histogram(config)
    torch.set_num_threads(int(config.num_threads))
    torch.manual_seed(int(config.seed))
    profiler = FullForwardProfiler(config, metadata)
    results = calculate_cases(histogram, metadata["patch_count"], profiler)
    source = {
        name: {"path": str(source_path.resolve()), "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest()}
        for name, source_path in (("histogram", path), ("metadata", path.with_suffix(".metadata.json")))
    }
    result = {
        "schema_version": 1, "task": metadata["task"],
        "config": OmegaConf.to_container(config, resolve=True),
        "source": source, "model": profiler.model_metadata,
        "versions": {"torch": torch.__version__, "timm": timm.__version__, "python": platform.python_version()},
        "population": {
            key: metadata[key] for key in ("task_examples", "counted_sequences", "views_per_example")
        },
        "accounting": {
            "counter": "torch.utils.flop_counter.FlopCounterMode",
            "multiply_add_flops": 2, "gflops_divisor": 1_000_000_000,
            "scope": "registered matrix/conv forward FLOPs per task prediction",
            "included": ["full dense patch embedding", "attention projections/products", "MLP projections",
                         "ToMe matching matrix products", "task head"],
            "excluded": ["actual configured scorer (replaced by synthetic retained-count mask)",
                         "normalization", "softmax/activations", "bias/residual additions", "reductions",
                         "sorting", "gathering/scattering", "other unregistered operations"],
            "fused_attention": False, "batch_size_per_backbone_forward": 1,
            "execution": (
                "sequential A then B backbone forwards, followed by one fused grasp head"
                if profiler.is_feel else "one backbone forward and task head per prediction"
            ),
            "lookup_key": "retained patch count k before transformer blocks; excludes CLS and rejected-patch summary",
            "lookup_unit": (
                "FLOPs per equal-k full grasp: two backbone views and one fused head"
                if profiler.is_feel else "FLOPs per task prediction"
            ),
            "aggregation": (
                "frequency-weighted equal-k full-grasp FLOPs over pooled per-view histogram; no further factor of two"
                if profiler.is_feel else "frequency-weighted FLOPs over retained-patch histogram"
            ),
            "limitations": "registered-op compute, not latency or exhaustive arithmetic; no grasp variance/quantiles inferred",
        },
        **results,
    }
    output_dir = Path(config.output_dir) if config.output_dir is not None else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{metadata['task']}__{metadata['scorer_variant']}__patch{metadata['patch_size']}__seed{metadata['seed']}"
    output = output_dir / f"{stem}__{config.model.name}__flops.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(result['cases'])} FLOP cases to {output}")
    return result


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).resolve().parents[3] / "configs"),
    config_name="flops",
)
def main(config: DictConfig) -> None:
    """Calculate FLOPs with ``python -m src.eval.flops task=... scorer=...``."""
    run(config)
