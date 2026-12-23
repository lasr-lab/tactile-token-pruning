"""Minimal SITR datasets using the static no-contact reference frame."""

from __future__ import annotations


from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from numpy.typing import DTypeLike
from PIL import Image
from torch.utils.data import Dataset

ArrayTransform = Callable[[np.ndarray], torch.Tensor]

SITR_OBJECT_CLASSIFICATION_SENSOR_NAMES: dict[int, str] = {
    0: "GelSight Mini",
    1: "DIGIT",
    2: "GelSight Hex",
    3: "GelSight Wedge",
    4: "GelSight Mini v2",
    5: "GelSight Mini v1_1",
    6: "GelSight Mini v1_2",
}

SITR_POSE_SENSOR_NAMES: dict[int, str] = {
    0: "GelSight Mini",
    1: "DIGIT",
    2: "GelSight Hex",
    3: "GelSight Wedge",
}


@dataclass(frozen=True)
class _ClassificationItem:
    sample_path: Path
    reference_path: Path
    label: int


@dataclass(frozen=True)
class _PoseItem:
    sample_paths: tuple[Path, ...]
    reference_path: Path
    location_paths: tuple[Path, ...]


def subtract_reference(sample: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return sample minus reference as a float32 RGB difference image."""
    if sample.shape != reference.shape:
        raise ValueError(
            f"sample shape {sample.shape} must match reference shape {reference.shape}"
        )
    return sample.astype(np.float32) - reference.astype(np.float32)


def _to_chw_float_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert an HWC image array to a CHW float32 tensor without rescaling."""
    if image.ndim != 3:
        raise ValueError(f"expected HWC image array, got shape {image.shape}")
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()


def _load_rgb(path: Path, *, dtype: DTypeLike = np.float32) -> np.ndarray:
    """Load an RGB image as an HWC array and reject unexpected modes."""
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"expected RGB image at {path}, got mode {image.mode}")
        return np.asarray(image, dtype=dtype)


def _indexed_dirs(root: Path, prefix: str) -> dict[int, Path]:
    """Map directories named like prefix_0000 to their integer IDs."""
    directories: dict[int, Path] = {}
    for path in sorted(root.glob(f"{prefix}_*")):
        if not path.is_dir():
            continue
        # Python 3.8 has no str.removeprefix. The glob guarantees this prefix,
        # so slicing produces exactly the same suffix as removeprefix did.
        directories[int(path.name[len(prefix) + 1 :])] = path
    if not directories:
        raise ValueError(f"no {prefix}_* directories found under {root}")
    return directories


def _selected_dirs(
    root: Path,
    prefix: str,
    ids: tuple[int, ...] | None,
) -> tuple[tuple[int, Path], ...]:
    """Return indexed directories in discovered or requested order."""
    directories = _indexed_dirs(root, prefix)
    selected_ids = tuple(sorted(directories)) if ids is None else ids
    missing = [idx for idx in selected_ids if idx not in directories]
    if missing:
        raise FileNotFoundError(
            f"missing {prefix} directories under {root}: "
            + ", ".join(f"{prefix}_{idx:04d}" for idx in missing)
        )
    return tuple((idx, directories[idx]) for idx in selected_ids)


def _select_sample_paths(
    paths: Sequence[Path],
    sample_index_range: tuple[int, int] | None,
) -> tuple[Path, ...]:
    """Select numeric sample stems in a half-open range."""
    if sample_index_range is None:
        return tuple(paths)
    start, stop = sample_index_range
    return tuple(path for path in paths if start <= int(path.stem) < stop)


# Originally this inherited from Dataset[dict[str, torch.Tensor]]. Base classes
# are evaluated despite postponed annotations, and Jetson's Python 3.8 cannot
# evaluate dict[...], so the runtime base is intentionally unparameterized.
class SitrObjectClassificationDataset(Dataset):
    """SITR object classification frames with one static reference per sensor."""

    def __init__(
        self,
        root: str | Path,
        *,
        sensor_ids: list[int] | tuple[int, ...] | None = None,
        class_ids: list[int] | tuple[int, ...] | None = None,
        sample_index_range: Sequence[int] | None = None,
        transform: ArrayTransform = _to_chw_float_tensor,
        reference_transform: ArrayTransform = _to_chw_float_tensor,
        cache: bool = False,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.reference_transform = reference_transform
        self.sample_index_range = (
            None
            if sample_index_range is None
            else (int(sample_index_range[0]), int(sample_index_range[1]))
        )

        sensors = _selected_dirs(
            self.root, "sensor", None if sensor_ids is None else tuple(sensor_ids)
        )
        first_samples_dir = sensors[0][1] / "samples"
        classes = _selected_dirs(
            first_samples_dir, "class", None if class_ids is None else tuple(class_ids)
        )
        if class_ids is None:
            expected_class_ids = tuple(class_id for class_id, _ in classes)
            for _, sensor_dir in sensors[1:]:
                samples_dir = sensor_dir / "samples"
                discovered_class_ids = tuple(sorted(_indexed_dirs(samples_dir, "class")))
                if discovered_class_ids != expected_class_ids:
                    raise ValueError(
                        f"class directories differ under {samples_dir}: "
                        f"expected {expected_class_ids}, got {discovered_class_ids}"
                    )

        self.sensor_ids = tuple(sensor_id for sensor_id, _ in sensors)
        self.class_ids = tuple(class_id for class_id, _ in classes)
        class_to_label = {class_id: label for label, class_id in enumerate(self.class_ids)}

        items: list[_ClassificationItem] = []
        for sensor_id, sensor_dir in sensors:
            reference_path = sensor_dir / "calibration" / "0000.png"
            if not reference_path.is_file():
                raise FileNotFoundError(reference_path)
            for class_id in self.class_ids:
                class_dir = sensor_dir / "samples" / f"class_{class_id:04d}"
                if not class_dir.is_dir():
                    raise FileNotFoundError(class_dir)
                sample_paths = tuple(sorted(class_dir.glob("*.png")))
                if not sample_paths:
                    raise ValueError(f"no sample PNGs found under {class_dir}")
                sample_paths = _select_sample_paths(
                    sample_paths,
                    self.sample_index_range,
                )
                items.extend(
                    _ClassificationItem(
                        sample_path=sample_path,
                        reference_path=reference_path,
                        label=class_to_label[class_id],
                    )
                    for sample_path in sample_paths
                )
        self._items = tuple(items)
        if not self._items:
            raise ValueError(f"no classification items selected under {self.root}")
        self._image_cache = (
            {
                path: _load_rgb(path, dtype=np.uint8)
                for path in sorted(
                    {item.sample_path for item in self._items}
                    | {item.reference_path for item in self._items}
                )
            }
            if cache
            else None
        )

    def __len__(self) -> int:
        return len(self._items)

    def sample_id(self, index: int) -> str:
        """Return a root-independent identifier for one classification frame."""
        return self._items[index].sample_path.relative_to(self.root).as_posix()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self._items[index]
        reference = (
            _load_rgb(item.reference_path)
            if self._image_cache is None
            else self._image_cache[item.reference_path].astype(np.float32, copy=True)
        )
        sample = (
            _load_rgb(item.sample_path)
            if self._image_cache is None
            else self._image_cache[item.sample_path].astype(np.float32, copy=True)
        )
        return {
            # "sample": self.transform(subtract_reference(sample, reference)),
            "sample": self.transform(sample),
            "reference": self.reference_transform(reference),
            "label": torch.tensor(item.label, dtype=torch.long),
        }


# Originally this inherited from Dataset[dict[str, torch.Tensor]]. Base classes
# are evaluated despite postponed annotations, and Jetson's Python 3.8 cannot
# evaluate dict[...], so the runtime base is intentionally unparameterized.
class SitrPoseEstimationDataset(Dataset):
    """SITR frame pairs with displacement targets, or single frames with positions."""

    def __init__(
        self,
        root: str | Path,
        *,
        sensor_ids: list[int] | tuple[int, ...] | None = None,
        location_dims: int | None = 3,
        paired_frames: bool = True,
        sample_index_range: Sequence[int] | None = None,
        transform: ArrayTransform = _to_chw_float_tensor,
        reference_transform: ArrayTransform = _to_chw_float_tensor,
        cache: bool = False,
    ) -> None:
        self.root = Path(root)
        if location_dims is not None and location_dims <= 0:
            raise ValueError("location_dims must be positive or None")
        self.location_dims = location_dims
        self.paired_frames = paired_frames
        self.transform = transform
        self.reference_transform = reference_transform
        self.sample_index_range = (
            None
            if sample_index_range is None
            else (int(sample_index_range[0]), int(sample_index_range[1]))
        )

        sensors = _selected_dirs(
            self.root, "sensor", None if sensor_ids is None else tuple(sensor_ids)
        )
        self.sensor_ids = tuple(sensor_id for sensor_id, _ in sensors)

        items: list[_PoseItem] = []
        for _, sensor_dir in sensors:
            reference_path = sensor_dir / "calibration" / "0000.png"
            if not reference_path.is_file():
                raise FileNotFoundError(reference_path)

            samples_dir = sensor_dir / "samples"
            sample_paths = tuple(sorted(samples_dir.rglob("*.png")))
            if not sample_paths:
                raise ValueError(f"no sample PNGs found under {samples_dir}")
            sample_paths = _select_sample_paths(
                sample_paths,
                self.sample_index_range,
            )

            trajectories: dict[Path, list[tuple[Path, Path]]] = {}
            for sample_path in sample_paths:
                location_path = (
                    sensor_dir
                    / "locations"
                    / sample_path.relative_to(samples_dir).with_suffix(".npy")
                )
                if not location_path.is_file():
                    raise FileNotFoundError(location_path)
                trajectories.setdefault(sample_path.parent, []).append(
                    (sample_path, location_path)
                )

            for trajectory in trajectories.values():
                frames_per_item = (
                    zip(trajectory, trajectory[1:])
                    if paired_frames else ((frame,) for frame in trajectory)
                )
                for frames in frames_per_item:
                    items.append(
                        _PoseItem(
                            sample_paths=tuple(frame[0] for frame in frames),
                            reference_path=reference_path,
                            location_paths=tuple(frame[1] for frame in frames),
                        )
                    )
        self._items = tuple(items)
        if not self._items:
            raise ValueError(f"no pose {'pairs' if paired_frames else 'frames'} selected under {self.root}")
        self._image_cache = (
            {
                path: _load_rgb(path, dtype=np.uint8)
                for path in sorted(
                    {item.reference_path for item in self._items}
                    | {path for item in self._items for path in item.sample_paths}
                )
            }
            if cache
            else None
        )
        self._location_cache = (
            {
                path: np.load(path)
                for path in sorted(
                    {path for item in self._items for path in item.location_paths}
                )
            }
            if cache
            else None
        )

    def __len__(self) -> int:
        return len(self._items)

    def sample_id(self, index: int) -> str:
        """Return a root-independent identifier for a single frame or ordered pair."""
        return "->".join(
            path.relative_to(self.root).as_posix()
            for path in self._items[index].sample_paths
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self._items[index]
        reference = (
            _load_rgb(item.reference_path)
            if self._image_cache is None
            else self._image_cache[item.reference_path].astype(np.float32, copy=True)
        )
        frames = [
            _load_rgb(path)
            if self._image_cache is None
            else self._image_cache[path].astype(np.float32, copy=True)
            for path in item.sample_paths
        ]
        locations = []
        for path in item.location_paths:
            location = np.load(path) if self._location_cache is None else self._location_cache[path]
            if location.ndim != 1:
                raise ValueError(f"expected 1D location at {path}, got shape {location.shape}")
            if self.location_dims is not None and location.shape[0] < self.location_dims:
                raise ValueError(
                    f"location at {path} has {location.shape[0]} values, "
                    f"expected at least {self.location_dims}"
                )
            locations.append(location[: self.location_dims])
        label = locations[1] - locations[0] if self.paired_frames else locations[0]
        return {
            "sample": torch.cat([self.transform(frame) for frame in frames], dim=0),
            "reference": self.reference_transform(reference),
            "label": torch.tensor(label, dtype=torch.float32),
        }
