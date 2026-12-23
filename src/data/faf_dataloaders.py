"""FeelAnyForce force data for reference-conditioned pruning.

Dataset conventions follow ``prgumd/FeelAnyForce``: CSV fields and force
components in ``dataset.py``, preprocessing in ``training_multi_head.py``,
and background encoding in ``online_test.py``.
https://github.com/prgumd/FeelAnyForce
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Resize

NO_CONTACT_VALUE = 127


@dataclass(frozen=True)
class _ForceItem:
    sample_path: Path
    scoring_sample_path: Path
    label: np.ndarray


def _load_rgb(path: Path) -> np.ndarray:
    """Load one tactile frame as an RGB uint8 array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def recover_background(raw: np.ndarray, nobg: np.ndarray) -> np.ndarray:
    """Recover the no-contact background from raw and background-subtracted RGB."""
    recovered = (
        raw.astype(np.int16) - nobg.astype(np.int16) + NO_CONTACT_VALUE
    ) % 256
    return recovered.astype(np.uint8)


# Originally this inherited from Dataset[dict[str, torch.Tensor]]. Base classes
# are evaluated despite postponed annotations, and Jetson's Python 3.8 cannot
# evaluate dict[...], so the runtime base is intentionally unparameterized.
class FafForceDataset(Dataset):
    """FeelAnyForce raw and background-subtracted frames with 3D force labels."""

    def __init__(
        self,
        root: str | Path,
        labels_file: str | Path,
        sample_index_range: Sequence[int] | None = None,
        *,
        cache: bool = False,
        image_size: tuple[int, int] | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_transform = (
            Resize(image_size, antialias=True)
            if image_size is not None
            else None
        )
        with (self.root / labels_file).open(newline="") as file:
            rows = list(csv.DictReader(file))
        if sample_index_range is not None:
            rows = rows[int(sample_index_range[0]) : int(sample_index_range[1])]

        items: list[_ForceItem] = []
        for row in rows:
            tactile_path = Path(row["tactile"])
            nobg_parts = tuple(
                "tactile_nobg" if part == "tactile" else part
                for part in tactile_path.parts
            )
            label = np.fromstring(
                row["FT"].strip("[]").replace(",", " "),
                dtype=np.float32,
                sep=" ",
            )[:3]
            items.append(
                _ForceItem(
                    sample_path=self.root / tactile_path,
                    scoring_sample_path=self.root.joinpath(*nobg_parts),
                    label=label,
                )
            )
        self._items = tuple(items)
        self._image_cache = (
            {
                path: _load_rgb(path)
                for path in sorted(
                    {
                        path
                        for item in self._items
                        for path in (item.sample_path, item.scoring_sample_path)
                    }
                )
            }
            if cache
            else None
        )

    def __len__(self) -> int:
        return len(self._items)

    def sample_id(self, index: int) -> str:
        """Return the manifest-relative raw tactile frame path."""
        return self._items[index].sample_path.relative_to(self.root).as_posix()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self._items[index]
        sample = (
            _load_rgb(item.sample_path)
            if self._image_cache is None
            else self._image_cache[item.sample_path]
        )
        scoring_sample = (
            _load_rgb(item.scoring_sample_path)
            if self._image_cache is None
            else self._image_cache[item.scoring_sample_path]
        )
        sample_tensor = torch.from_numpy(
            np.ascontiguousarray(sample.transpose(2, 0, 1))
        ).float()
        scoring_sample_tensor = torch.from_numpy(
            np.ascontiguousarray(scoring_sample.transpose(2, 0, 1))
        ).float()
        reference_tensor = torch.full_like(sample_tensor, float(NO_CONTACT_VALUE))
        if self.image_transform is not None:
            sample_tensor = self.image_transform(sample_tensor)
            scoring_sample_tensor = self.image_transform(scoring_sample_tensor)
            reference_tensor = self.image_transform(reference_tensor)
        return {
            "sample": sample_tensor,
            "scoring_sample": scoring_sample_tensor,
            "reference": reference_tensor,
            "label": torch.from_numpy(item.label.copy()),
        }


__all__ = ["FafForceDataset", "NO_CONTACT_VALUE", "recover_background"]
