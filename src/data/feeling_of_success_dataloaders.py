"""The Feeling of Success grasp classification data."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import (
    Compose,
    RandomCrop,
    RandomHorizontalFlip,
    RandomVerticalFlip,
)

FEELING_OF_SUCCESS_PHASES = ("before", "during", "after")
FEELING_OF_SUCCESS_GELSIGHT_NAMES = ("gelsightA", "gelsightB")
FEELING_OF_SUCCESS_RGB_VIEW_NAMES = (
    *(f"kinectA_rgb_{phase}" for phase in FEELING_OF_SUCCESS_PHASES),
    *(
        f"{sensor}_{phase}"
        for sensor in FEELING_OF_SUCCESS_GELSIGHT_NAMES
        for phase in FEELING_OF_SUCCESS_PHASES
    ),
)


@dataclass(frozen=True)
class FeelingOfSuccessRecord:
    """Immutable location and target metadata for one grasp trial."""

    h5_path: Path
    trial_key: str
    object_name: str
    label: int


def index_feeling_of_success_trials(
    root: str | Path,
) -> tuple[FeelingOfSuccessRecord, ...]:
    """Index trial metadata from every dataset shard without loading images."""
    root_path = Path(root)
    h5_paths = tuple(sorted(root_path.glob("calandra_corl2017_*.h5")))
    if not h5_paths:
        raise ValueError(f"no Feeling of Success HDF5 shards found under {root_path}")

    records: list[FeelingOfSuccessRecord] = []
    for h5_path in h5_paths:
        with h5py.File(h5_path, "r") as file:
            trials = file["data"]
            trial_keys = sorted(
                trials,
                key=lambda key: int(key[1:]),
            )
            for trial_key in trial_keys:
                trial = trials[trial_key]
                object_name = trial.attrs["object_name"]
                if isinstance(object_name, bytes):
                    object_name = object_name.decode("utf-8")
                records.append(
                    FeelingOfSuccessRecord(
                        h5_path=h5_path,
                        trial_key=trial_key,
                        object_name=str(object_name),
                        label=int(trial.attrs["is_gripping"]),
                    )
                )
    return tuple(records)


def _read_rgb_views(
    trial: h5py.Group,
    view_names: Sequence[str],
    *,
    image_size: Sequence[int] = (224, 224),
) -> dict[str, np.ndarray]:
    """Read and resize selected RGB views from one open trial group."""
    height, width = int(image_size[0]), int(image_size[1])
    views: dict[str, np.ndarray] = {}
    for view_name in view_names:
        views[view_name] = np.array(
            Image.fromarray(trial[view_name][...]).resize(
                (width, height),
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
    return views


def load_feeling_of_success_rgb_views(
    record: FeelingOfSuccessRecord,
    view_names: Sequence[str] = FEELING_OF_SUCCESS_RGB_VIEW_NAMES,
    *,
    image_size: Sequence[int] = (224, 224),
) -> dict[str, np.ndarray]:
    """Load selected RGB views through the shared bilinear resize path."""
    with h5py.File(record.h5_path, "r") as file:
        return _read_rgb_views(
            file["data"][record.trial_key],
            view_names,
            image_size=image_size,
        )


class FeelingOfSuccessDataset(Dataset):
    """Both GelSight during frames and their matching "before" as static no-bg references."""

    def __init__(
        self,
        root: str | Path,
        *,
        split: str,
        split_file: str | Path,
        seed: int,
        balanced: bool,
        image_size: Sequence[int] = (224, 224),
        sample_index_range: Sequence[int] | None = None,
        cache: bool = False,
        augment: bool = False,
        augmentations: Mapping[str, Any] | None = None,
        records: Sequence[FeelingOfSuccessRecord] | None = None,
    ) -> None:
        """Already selected records bypass indexing and split filtering."""
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self._sample_view_names = tuple(
            f"{sensor_name}_during"
            for sensor_name in FEELING_OF_SUCCESS_GELSIGHT_NAMES
        )
        self._reference_view_names = tuple(
            f"{sensor_name}_before"
            for sensor_name in FEELING_OF_SUCCESS_GELSIGHT_NAMES
        )
        self._view_names = (*self._sample_view_names, *self._reference_view_names)
        augmentation_config = augmentations or {}
        if not augment or not augmentation_config.get("enabled", False):
            augmentation_config = {}
        random_crop_config = augmentation_config.get("random_crop", {})
        random_crop_enabled = bool(random_crop_config.get("enabled", False))
        resize_size = random_crop_config.get("resize_size", self.image_size)
        self._load_image_size = (
            (int(resize_size[0]), int(resize_size[1]))
            if random_crop_enabled
            else self.image_size
        )
        if random_crop_enabled and any(
            source < target
            for source, target in zip(self._load_image_size, self.image_size)
        ):
            raise ValueError("random-crop resize size must cover the output size")
        transforms = []
        if random_crop_enabled:
            transforms.append(RandomCrop(self.image_size))
        horizontal_flip_probability = float(
            augmentation_config.get("horizontal_flip_probability", 0.0)
        )
        if horizontal_flip_probability > 0:
            transforms.append(RandomHorizontalFlip(horizontal_flip_probability))
        vertical_flip_probability = float(
            augmentation_config.get("vertical_flip_probability", 0.0)
        )
        if vertical_flip_probability > 0:
            transforms.append(RandomVerticalFlip(vertical_flip_probability))
        self._augmentation = Compose(transforms)

        if records is None:
            root_path = Path(root)
            records = index_feeling_of_success_trials(root_path)
            split_manifest = np.load(
                root_path / split_file,
                allow_pickle=True,
            ).item()
            manifest_split = "val" if split == "validation" else split
            object_names = frozenset(split_manifest[manifest_split])
            selected = tuple(
                record for record in records if record.object_name in object_names
            )
        else:
            selected = tuple(records)
        if sample_index_range is not None:
            selected = selected[
                int(sample_index_range[0]) : int(sample_index_range[1])
            ]
        # The paper's released implementation also downsamples both outcomes to
        # the minority count; see grasp_cnn/grasp_net.py around line 260:
        # https://github.com/robertocalandra/the-feeling-of-success/blob/master/manu_sawyer/src/grasp_cnn/grasp_net.py#L260
        if balanced and split == "train":
            by_label = {
                label: [record for record in selected if record.label == label]
                for label in (0, 1)
            }
            retained_per_label = min(len(records) for records in by_label.values())
            rng = random.Random(seed)
            retained = {
                record
                for label_records in by_label.values()
                for record in rng.sample(label_records, retained_per_label)
            }
            selected = tuple(record for record in selected if record in retained)
        if not selected:
            raise ValueError(f"no Feeling of Success samples selected for {split}")
        self.records = selected
        self._image_cache: (
            dict[FeelingOfSuccessRecord, dict[str, np.ndarray]] | None
        ) = None
        if cache:
            records_by_path: dict[Path, list[FeelingOfSuccessRecord]] = {}
            for record in self.records:
                records_by_path.setdefault(record.h5_path, []).append(record)
            image_cache: dict[
                FeelingOfSuccessRecord,
                dict[str, np.ndarray],
            ] = {}
            for h5_path, shard_records in records_by_path.items():
                with h5py.File(h5_path, "r") as file:
                    for record in shard_records:
                        image_cache[record] = _read_rgb_views(
                            file["data"][record.trial_key],
                            self._view_names,
                            image_size=self._load_image_size,
                        )
            self._image_cache = image_cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        views = (
            load_feeling_of_success_rgb_views(
                record,
                self._view_names,
                image_size=self._load_image_size,
            )
            if self._image_cache is None
            else self._image_cache[record]
        )
        paired_views = torch.from_numpy(
            np.stack([views[name] for name in self._view_names]).transpose(0, 3, 1, 2)
        ).float()
        paired_views = self._augmentation(paired_views).contiguous()
        sample_tensor, reference_tensor = paired_views.chunk(2, dim=0)

        # The transformer receives both during views; the before views remain
        # pruning references and are not concatenated into model input channels.
        return {
            "sample": sample_tensor,
            "reference": reference_tensor,
            "label": torch.tensor(record.label, dtype=torch.long),
        }


__all__ = [
    "FEELING_OF_SUCCESS_GELSIGHT_NAMES",
    "FEELING_OF_SUCCESS_PHASES",
    "FEELING_OF_SUCCESS_RGB_VIEW_NAMES",
    "FeelingOfSuccessDataset",
    "FeelingOfSuccessRecord",
    "index_feeling_of_success_trials",
    "load_feeling_of_success_rgb_views",
]
