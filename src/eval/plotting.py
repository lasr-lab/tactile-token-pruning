"""Shared figure styling and exports; importing this module loads no run data."""

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullLocator


TASK_DEFINITIONS = {
    "object_sitr": ("Object classification (↑)", "Accuracy"),
    "feeling_of_success": ("Grasp success (↑)", "Accuracy"),
    "force_faf": ("Force estimation (↓)", "RMSE (N)"),
    "pose_sitr": ("Pose estimation (↓)", "RMSE (mm)"),
}
TASKS = tuple(TASK_DEFINITIONS)
REGIME_TITLES = {"pretrain": "Pretrained", "scratch": "Scratch"}


def apply_style(style: Literal["tnr", "custom", "default"] = "tnr") -> None:
    """Apply custom defaults with Liberation Serif or CMU, or the original style."""
    use_custom = style in {"tnr", "custom"}
    plt.style.use("default")
    if use_custom:
        style_dir = Path(__file__).resolve().parent
        plt.style.use(style_dir / "custom.mplstyle")
        if style == "tnr":
            plt.rcParams["font.family"] = "Liberation Serif"
            plt.rcParams["pdf.fonttype"] = 42
        else:
            font_manager.fontManager.addfont(str(style_dir / "fonts" / "cmunss.otf"))
        font_manager.findfont(
            font_manager.FontProperties(
                family=plt.rcParams["font.family"], weight=plt.rcParams["font.weight"],
            ),
            fallback_to_default=False,
        )
    else:
        plt.rcParams.update(
            {
                "font.size": 14,
                "axes.titlesize": 16,
                "axes.labelsize": 14,
                "xtick.labelsize": 13,
                "ytick.labelsize": 13,
                "legend.fontsize": 12,
            }
        )
    plt.rcParams["errorbar.capsize"] = 1.5 if use_custom else 3


def configure_inline_figures() -> None:
    """Use portable SVG notebook outputs with stable content for Git diffs.

    Call after apply_style. Store only SVG, with font outlines, instead of
    embedding additional raster copies. Fixed IDs and no timestamp keep
    identical figures reproducible within the same Matplotlib environment.
    """
    from matplotlib_inline.backend_inline import set_matplotlib_formats

    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["svg.hashsalt"] = "tactile-token-pruning"
    set_matplotlib_formats("svg", metadata={"Date": None})


def figure_layouts(use_custom: bool) -> dict[str, dict[str, Any]]:
    """Return independent 2×2 and 1×4 layouts for the selected style."""
    return {
        "2x2": {
            "shape": (2, 2),
            "figsize": (3.5, 3.9) if use_custom else (15, 15),
            "layout_rect": (0, 0.08, 1, 1),
        },
        "1x4": {
            "shape": (1, 4),
            "figsize": (7, 2.25) if use_custom else (24, 6),
            "layout_rect": (0, 0.12, 1, 1),
        },
    }


def style_axis(
    axis: Axes,
    grid_axis: str,
    *,
    use_custom: bool,
    categorical: bool = False,
) -> None:
    """Apply ticks and grids without changing plotted quantities or scales."""
    if use_custom:
        axis.grid(False)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if not categorical:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.yaxis.set_minor_locator(NullLocator())
    else:
        axis.grid(axis=grid_axis, alpha=0.25)


def save_figure(
    figure: Figure,
    output_dir: str | Path,
    filename_stem: str,
) -> tuple[Path, Path]:
    """Save a 300-dpi PNG and vector PDF of the same figure."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    png = output_path / f"{filename_stem}.png"
    pdf = output_path / f"{filename_stem}.pdf"
    figure.savefig(png, dpi=300, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    return png, pdf
