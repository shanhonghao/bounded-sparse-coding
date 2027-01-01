"""Aligned grayscale maps. White is positive, black negative and gray zero."""
from math import ceil

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def _numpy_grid(values, *, rows):
    """Standalone version of the signed, one-pixel-border grid for 16 x 16 patches."""
    cols = ceil(len(values) / rows)
    grid = np.full((17 * rows + 1, 17 * cols + 1), -1, dtype=values.dtype)
    for i, tile in enumerate(values):
        r, c = divmod(i, cols)
        y, x = 17 * r + 1, 17 * c + 1
        grid[y:y+16, x:x+16] = tile.reshape(16, 16) / (np.max(np.abs(tile)) or 1)
    return grid


# Use the original research renderer when installed. The standalone version
# reproduces its signed per-tile scaling and layout using only NumPy.
try:
    from boundedsparsecoding.viz.dictionaries import render_dictionary_grid
except ModuleNotFoundError as exc:
    if exc.name != "boundedsparsecoding":
        raise
    render_dictionary_grid = _numpy_grid


def compare(pairs, *, count=None, columns=8, title=None):
    """Each row is (label, synthesis, RF, split-half cosines or None).

    Supply the same number of maps per row or select a common prefix with count.
    The unit at a given position is matched left to right, not across fits.
    """
    n = len(pairs[0][1]) if count is None else count
    if n < 1 or columns < 1:
        raise ValueError("count and columns must be positive")
    rows = ceil(n / columns)
    cols = ceil(n / rows)
    height = 5.3 * rows / cols + .46
    fig, axes = plt.subplots(len(pairs), 2, squeeze=False,
                             figsize=(12, height * len(pairs) + .5),
                             layout="constrained")
    if title:
        fig.suptitle(title, fontsize=16, color="#183e50", fontweight="bold")
    for axrow, (label, synthesis, fields, cosines) in zip(axes, pairs):
        if fields.shape != synthesis.shape or fields.shape[1] != 256 or n > len(fields):
            raise ValueError("Each pair needs matching rows of 256 pixel values")
        for ax, values, kind in zip(axrow, (synthesis, fields), ("Synthesis", "Receptive field")):
            grid = render_dictionary_grid(values[:n], rows=rows)
            ax.imshow(grid, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_title(f"{label}   ·   {kind}", fontsize=12, color="#234658", loc="left")
            ax.set_axis_off()
            if cosines is not None:
                for i in np.flatnonzero(~(cosines[:n] >= .90)):
                    r, c = divmod(int(i), cols)
                    ax.add_patch(Rectangle((c*17+.5, r*17+.5), 16, 16,
                                           fill=False, edgecolor="#f3b42a", linewidth=1.4))
    return fig


def plot_fit(fit, *, count=None):
    """Show corresponding units side by side, one figure per layer."""
    figures = []
    for i, (s, rf, cosine) in enumerate(zip(fit.synthesis, fit.fields, fit.cosines), 1):
        n = len(s) if count is None else min(count, len(s))
        label = f"Layer {i}" if len(fit.fields) > 1 else f"{len(s)} units"
        figures.append(compare([(label, s, rf, cosine)], count=n,
                               columns=ceil(n ** .5) if n > 32 else 8))
    return figures
