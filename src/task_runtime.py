"""Shared construction, analysis, and reproducibility helpers for tactile tasks."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.algorithm.scoring import (
    BrightnessSaturationMasking,
    PairwiseOr,
    Random,
    ScoringFunction,
)
from src.algorithm.tome import apply_tome_patch
from src.data.faf_dataloaders import FafForceDataset
from src.data.feeling_of_success_dataloaders import FeelingOfSuccessDataset
from src.data.sitr_dataloaders import (
    SitrObjectClassificationDataset,
    SitrPoseEstimationDataset,
)
from src.model.anytouch import ANYTOUCH_MODEL_NAME
from src.model.feeling_of_success import FeelingOfSuccessClassifier
from src.model.sitr import SitrPoseRegressor, flatten_sitr_pose_pair
from src.model.task import SitrTask
from src.model.vit import create_tactile_pruned_vit
from src.utils.metrics import save_scalar_metrics
from src.utils.wandb import WandbRun

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def configure_deterministic_execution(enabled: bool) -> None:
    """Enable fail-fast deterministic PyTorch and CUDA execution."""
    if not enabled:
        return
    if torch.cuda.is_initialized():
        raise RuntimeError(
            "deterministic execution must be configured before CUDA is initialized"
        )

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_scorer(config: DictConfig) -> ScoringFunction:
    """Instantiate the scorer and adapt reference-based scorers for frame pairs."""
    scorer = instantiate(config.scorer.instance)
    if (
        config.data.paired_frames
        and not bool(config.model.get("separate_pose_frames", False))
        and not isinstance(scorer, (BrightnessSaturationMasking, Random))
    ):
        return PairwiseOr(scorer)
    return scorer


def build_task(
    config: DictConfig,
    scorer: ScoringFunction | None = None,
) -> SitrTask:
    """Build the configured pruned timm ViT and task adapter."""
    tome_r: int | None = None
    if bool(config.tome.enabled):
        if str(config.scorer.name) != "dense":
            raise ValueError(
                "ToMe is only supported with scorer=dense; TTP + ToMe is not supported"
            )
        configured_r = config.tome.r
        if (
            isinstance(configured_r, bool)
            or not isinstance(configured_r, int)
            or configured_r < 0
        ):
            raise ValueError("tome.r must be a non-negative integer")
        tome_r = configured_r
    scorer = build_scorer(config) if scorer is None else scorer
    model_kwargs = OmegaConf.to_container(config.model.kwargs, resolve=True)
    assert isinstance(model_kwargs, dict)
    if isinstance(model_kwargs.get("img_size"), list):
        model_kwargs["img_size"] = tuple(model_kwargs["img_size"])
    model_name = str(config.model.name)
    if model_name == ANYTOUCH_MODEL_NAME:
        if config.model.get("checkpoint_path") is not None:
            model_kwargs.setdefault("checkpoint_path", config.model.checkpoint_path)
        if config.model.get("sensor_index") is not None:
            model_kwargs.setdefault("sensor_index", int(config.model.sensor_index))
    dataset_type = config.data.get("dataset_type")
    separate_pose_frames = (
        config.task.task_type == "pose"
        and bool(config.data.paired_frames)
        and bool(config.model.get("separate_pose_frames", False))
    )
    if dataset_type == "feeling_of_success" or separate_pose_frames:
        model_kwargs["num_classes"] = 0
    model = create_tactile_pruned_vit(
        model_name,
        scorer,
        pretrained=config.model.pretrained,
        pretrained_normalization=config.model.pretrained_normalization,
        use_positional_embeddings=config.model.use_positional_embeddings,
        input_value_range=tuple(config.preprocessing.value_range),
        **model_kwargs,
    )
    if tome_r is not None:
        model = apply_tome_patch(model)
        model.r = tome_r
    if dataset_type == "feeling_of_success":
        model = FeelingOfSuccessClassifier(model)
    elif separate_pose_frames:
        model = SitrPoseRegressor(model, output_dim=int(config.task.output_dim))
    if config.model.get("linear_probe", False):
        model.requires_grad_(False)
        model.head.requires_grad_(True)

    optimizer_config = OmegaConf.to_container(config.optimizer, resolve=True)
    assert isinstance(optimizer_config, dict)
    optimizer_name = str(optimizer_config.pop("name"))
    optimizer_weight_decay = optimizer_config.get("weight_decay")
    optimizer_factory = partial(
        getattr(torch.optim, optimizer_name),
        **optimizer_config,
    )
    lr_scheduler_config = config.get("lr_scheduler")
    scheduler_factory = (
        instantiate(lr_scheduler_config)
        if lr_scheduler_config is not None
        else None
    )
    return SitrTask(
        model,
        task_type=config.task.task_type,
        criterion=instantiate(config.task.criterion),
        optimizer_factory=optimizer_factory,
        optimizer_weight_decay=optimizer_weight_decay,
        learning_rate_scheduler_factory=scheduler_factory,
        macro_f1=bool(config.task.get("macro_f1", False)),
    )


def build_sensor_datasets(
    config: DictConfig,
    split: str,
    sample_index_range: Sequence[int] | None,
    *,
    augment: bool = False,
) -> dict[int, Dataset[dict[str, torch.Tensor]]]:
    """Build independently retained datasets for the configured task."""
    dataset_type = config.data.get("dataset_type")
    if dataset_type == "feeling_of_success":
        dataset = FeelingOfSuccessDataset(
            Path(config.paths.feeling_of_success_dataset_root),
            split=split,
            split_file=str(config.data.split_file),
            seed=int(config.seed),
            balanced=bool(config.data.balanced),
            image_size=tuple(config.data.img_size),
            sample_index_range=sample_index_range,
            cache=bool(config.data.cache),
            # IMPORTANT: True here does not enable augmentation by itself.
            # Augmentation must also be enabled in the dataset config.
            augment=augment,
            augmentations=config.data.augmentations,
        )
        return {0: dataset}

    if dataset_type == "faf_force":
        image_size = (
            tuple(config.model.kwargs.img_size)
            if str(config.model.name) == ANYTOUCH_MODEL_NAME
            else None
        )
        return {
            0: FafForceDataset(
                Path(config.paths.faf_dataset_root),
                labels_file=split,
                sample_index_range=sample_index_range,
                cache=bool(config.data.cache),
                image_size=image_size,
            )
        }

    root = Path(config.paths.dataset_root) / config.data.dataset_subdir / split
    datasets: dict[int, Dataset[dict[str, torch.Tensor]]] = {}
    for sensor_id in config.data.sensor_ids:
        if config.task.task_type == "classification":
            dataset = SitrObjectClassificationDataset(
                root,
                sensor_ids=[int(sensor_id)],
                class_ids=list(config.data.class_ids),
                sample_index_range=sample_index_range,
                cache=bool(config.data.cache),
            )
        else:
            dataset = SitrPoseEstimationDataset(
                root,
                sensor_ids=[int(sensor_id)],
                location_dims=int(config.data.location_dims),
                paired_frames=bool(config.data.paired_frames),
                sample_index_range=sample_index_range,
                cache=bool(config.data.cache),
            )
        datasets[int(sensor_id)] = dataset
    return datasets


def concatenate_sensor_datasets(
    datasets: Mapping[int, Dataset[dict[str, torch.Tensor]]],
) -> ConcatDataset[dict[str, torch.Tensor]]:
    """Concatenate per-sensor datasets in their configured insertion order."""
    return ConcatDataset(list(datasets.values()))


def build_dataloader(
    dataset: Dataset[dict[str, torch.Tensor]],
    loader_config: DictConfig,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Build a deterministically seeded task dataloader."""
    num_workers = int(loader_config.num_workers)
    return DataLoader(
        dataset,
        batch_size=int(loader_config.batch_size),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(loader_config.pin_memory),
        persistent_workers=bool(loader_config.persistent_workers) and num_workers > 0,
        drop_last=bool(loader_config.drop_last),
        generator=torch.Generator().manual_seed(seed),
    )



def save_reproducibility_metadata(
    config: DictConfig,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Save the resolved config and seed in the run directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    resolved_config = OmegaConf.to_container(config, resolve=True)
    metadata = {
        "seed": int(config.seed),
        "config": resolved_config,
    }
    with (output_path / "run_metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
    (output_path / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(config, resolve=True)
    )
    return metadata


def save_metrics(
    metrics: Mapping[str, Any],
    output_dir: str | Path,
    filename: str,
) -> dict[str, float | int | None]:
    """Save scalar metrics as JSON and return their Python representation."""
    return save_scalar_metrics(metrics, Path(output_dir) / filename)
