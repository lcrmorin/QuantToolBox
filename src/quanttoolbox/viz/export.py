"""Save Matplotlib figures in selected formats and resolutions.

The export helper writes the requested variants into one output directory
using ``savefig``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure


def save_graphic(
    fig: matplotlib.figure.Figure,
    name: str,
    output_dir: str | Path = "Figures",
    formats: tuple[str, ...] = ("pdf", "png"),
    resolutions: tuple[int, ...] = (600, 300, 150),
) -> list[Path]:
    """Save a matplotlib figure in the given formats, each at the given
    DPI resolutions, into output_dir/<format>-<resolution>dpi/<name>.<format>.
    """
    output_dir = Path(output_dir)
    saved: list[Path] = []

    for fmt in formats:
        for dpi in resolutions:
            subdir = output_dir / f"{fmt}-{dpi}dpi"
            subdir.mkdir(parents=True, exist_ok=True)
            path = subdir / f"{name}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight", format=fmt)
            saved.append(path)

    return saved
