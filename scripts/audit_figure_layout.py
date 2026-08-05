"""Objective layout audit for the 3x3 Figure 1.

Renders the composite figure and checks every text element for
(1) bounding-box overlap with other text elements and (2) extension
beyond the figure canvas. Prints any violations found.
"""

from __future__ import annotations

import itertools
import sys

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, "scripts")
import act1_miao_figure1_v2 as F


def main() -> None:
    qwen = F.load_qwen_timepoints()
    model_dfs = {
        "Qwen3.6-35B-A3B": qwen,
        "Gemma-4-26B-A4B": F.load_model_timepoints(F.GEMMA_DIR),
        "gpt-oss-120b": F.load_model_timepoints(F.GPTOSS_DIR),
        "Mistral-Small-4-119B-2603": F.load_model_timepoints(F.MISTRAL_DIR),
    }
    vectors = F.load_expert_vectors()

    fig = plt.figure(figsize=(8.6, 8.0))
    gs = GridSpec(
        3, 3, figure=fig, hspace=0.58, wspace=0.42,
        left=0.15, right=0.985, top=0.95, bottom=0.055,
    )
    panels = [
        (0, 0, F.draw_panel_a, (qwen,), "a"),
        (0, 1, F.draw_panel_b, (model_dfs,), "b"),
        (0, 2, F.draw_panel_c, (qwen,), "c"),
        (1, 0, F.draw_panel_d, (), "d"),
        (1, 1, F.draw_panel_e, (), "e"),
        (1, 2, F.draw_panel_f, (qwen,), "f"),
        (2, 0, F.draw_panel_g, (vectors,), "g"),
        (2, 1, F.draw_panel_i, (vectors,), "i"),
    ]
    for row, col, func, args, label in panels:
        colspan = 2 if label == "i" else 1
        ax = fig.add_subplot(gs[row, col : col + colspan])
        func(ax, *args)
        ax.text(
            0.005, 1.0, f"({label})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left",
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for ax in fig.axes:
        legend_texts = []
        legend = ax.get_legend()
        if legend is not None:
            legend_texts = list(legend.get_texts())
        for t in ax.texts + legend_texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if not t.get_text():
                continue
            bb = t.get_window_extent(renderer=renderer)
            texts.append((t.get_text(), bb, ax))

    fig_w, fig_h = fig.canvas.get_width_height()
    clipped = [
        (txt, bb)
        for txt, bb, _ in texts
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig_w + 1 or bb.y1 > fig_h + 1
    ]
    overlaps = []
    for (t1, b1, a1), (t2, b2, a2) in itertools.combinations(texts, 2):
        ix = max(0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0))
        iy = max(0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
        if ix * iy > 20:
            area = min(b1.width * b1.height, b2.width * b2.height)
            if area > 0 and ix * iy / area > 0.15:
                overlaps.append((t1, t2, round(ix * iy / area, 2), a1, a2))

    print(f"text elements: {len(texts)}")
    print(f"clipped beyond canvas: {len(clipped)}")
    for txt, bb in clipped[:20]:
        print(f"  CLIP: {txt!r} bb=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})")
    print(f"text-text overlaps: {len(overlaps)}")
    for t1, t2, ratio, a1, a2 in overlaps[:30]:
        print(f"  OVERLAP {ratio:.2f}: {t1!r} (ax {id(a1) % 1000}) <-> {t2!r} (ax {id(a2) % 1000})")
    plt.close(fig)


if __name__ == "__main__":
    main()
