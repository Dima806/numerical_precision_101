"""Shared plotting style and helpers for saving figures (PNG) and data (JSON).

``apply_style`` gives every figure the same readable, colorblind-safe look.
``save_figure`` writes a PNG to the configured figure directory, and ``save_data``
writes the numbers behind a figure (or any result) to a JSON file, so every image
has a machine-readable companion.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.config import OutputConfig

# Okabe-Ito: a colorblind-safe palette. These role names are stable across notebooks.
PALETTE = {
    "naive": "#D55E00",  # the unstable algorithm (vermillion)
    "stable": "#009E73",  # the stable algorithm (bluish green)
    "stable_alt": "#0072B2",  # a second stable algorithm (blue)
    "exact": "#000000",  # the exact oracle (black)
    "accent": "#E69F00",  # highlights (orange)
    "muted": "#9A9A9A",  # gridlines and secondary marks
}


def apply_style() -> None:
    """Apply a consistent, readable matplotlib style to every figure."""
    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 4.8),
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 12.0,
            "axes.titlesize": 14.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": PALETTE["muted"],
            "grid.alpha": 0.25,
            "grid.linewidth": 0.8,
            "legend.fontsize": 11.0,
            "legend.frameon": False,
            "lines.linewidth": 2.2,
            "lines.markersize": 7.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "axes.unicode_minus": False,
            "axes.prop_cycle": plt.cycler(
                color=[
                    PALETTE["naive"],
                    PALETTE["stable"],
                    PALETTE["stable_alt"],
                    PALETTE["accent"],
                    PALETTE["exact"],
                    PALETTE["muted"],
                ]
            ),
        }
    )


def save_figure(fig: Figure, name: str, output: OutputConfig) -> Path:
    """Save a figure as a PNG under the configured figure directory; return its path."""
    directory = Path(output.figure_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=output.dpi)
    return path


def _json_default(value: object) -> object:
    """Make numpy scalars and arrays JSON-serializable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save_data(obj: object, name: str, output: OutputConfig) -> Path:
    """Save the numbers behind a figure (or any result) as JSON; return the path."""
    directory = Path(output.data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    return path
