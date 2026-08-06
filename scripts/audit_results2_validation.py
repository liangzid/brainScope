"""Objective layout audit for the Results 2 annotation validation figure.

Renders the three-panel composite exactly as the generator does and checks
every text element for (1) bounding-box overlap with other text elements and
(2) extension beyond the figure canvas. Prints any violations found so the
layout can be tuned against ground truth rather than by eye.
"""

from __future__ import annotations

import itertools
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, "scripts")
import plot_results2_figures as F


def main() -> None:
    """Build the validation figure and report text overlap and clipping."""
    data = F._load_validation_data()
    fig = F._build_validation_figure(data)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for ax in fig.axes:
        if "colorbar" in ax.get_label():
            continue
        legend_texts = []
        legend = ax.get_legend()
        if legend is not None:
            legend_texts = list(legend.get_texts())
        for t in ax.texts + legend_texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if not t.get_text():
                continue
            bb = t.get_window_extent(renderer=renderer)
            texts.append((t.get_text(), bb, ax, False))
        for t in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
            bb = t.get_window_extent(renderer=renderer)
            texts.append((t.get_text(), bb, ax, False))
    for legend in fig.legends:
        for t in legend.get_texts():
            bb = t.get_window_extent(renderer=renderer)
            texts.append((t.get_text(), bb, None, True))
    cbar_axes = [
        ax for ax in fig.axes
        if getattr(ax, "get_label", lambda: "")() and "colorbar" in ax.get_label()
    ]
    for cax in cbar_axes:
        label = cax.yaxis.label
        if label.get_text():
            bb = label.get_window_extent(renderer=renderer)
            texts.append((label.get_text(), bb, cax, False))
        for t in cax.yaxis.get_ticklabels():
            bb = t.get_window_extent(renderer=renderer)
            texts.append((t.get_text(), bb, cax, False))

    fig_w, fig_h = fig.canvas.get_width_height()
    clipped = [
        (txt, bb)
        for txt, bb, _, outside in texts
        if not outside
        and (bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig_w + 1 or bb.y1 > fig_h + 1)
    ]
    overlaps = []
    for (t1, b1, a1, _), (t2, b2, a2, _) in itertools.combinations(texts, 2):
        ix = max(0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0))
        iy = max(0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
        if ix * iy > 4:
            area = min(b1.width * b1.height, b2.width * b2.height)
            if area > 0 and ix * iy / area > 0.05:
                overlaps.append((t1, t2, round(ix * iy / area, 2), a1, a2))

    print(f"text elements: {len(texts)}")
    print(f"clipped beyond canvas: {len(clipped)}")
    for txt, bb in clipped[:30]:
        print(f"  CLIP: {txt!r} bb=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})")
    print(f"text-text overlaps: {len(overlaps)}")
    for t1, t2, ratio, a1, a2 in overlaps[:40]:
        loc1 = f"ax {id(a1) % 1000}" if a1 is not None else "fig legend"
        loc2 = f"ax {id(a2) % 1000}" if a2 is not None else "fig legend"
        print(f"  OVERLAP {ratio:.2f}: {t1!r} ({loc1}) <-> {t2!r} ({loc2})")
    plt.close(fig)


if __name__ == "__main__":
    main()
