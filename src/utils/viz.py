"""Shared plotting helpers so every phase saves reports/ figures consistently."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_fig(fig: plt.Figure, reports_dir: str | Path, name: str, dpi: int = 150) -> Path:
    """Save a figure into reports_dir/name (creates the dir if missing) and close it."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / name
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
