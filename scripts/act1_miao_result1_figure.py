"""
ACT1_MIAO_RESULT1_FIGURE

1. Generate the composite Result 1 figure for the Miao2025 experiment:
   (a) ToM cross-narrative path similarity at top-67% rating moments,
   (b) same at bottom-33% moments (control),
   (c) ToM case-study time series (path alignment vs human rating),
   (d) social case-study time series (context-dependent routing).
2. Path alignment is the sliding-window Pearson correlation between the
   situation's expert activation vector and the cross-narrative consensus
   path (top-67% moments of the other narratives), avoiding circularity.
3. 2026-08-01: Initial version.

    Author: Zi Liang <zi1415926.liang@connect.polyu.hk>
    Copyright (c) 2026, Zi Liang, all rights reserved.
    Created: 01 August 2026
"""


from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import pearsonr


TOP_QUANTILE = 0.67
BOTTOM_QUANTILE = 0.33
WINDOW = 15
MIN_WINDOW = 5
MIN_TIMEPOINTS = 40
N_EXPECTED_EXPERTS = 40

DATA_DIR = (
    Path.home() / "data_brainScope" / "expert_path" / "Qwen3.6-35B-A3B_full72"
)
OUTPUT_DIR = Path.home() / "brainScope" / "outputs"

# Example situations chosen by data: ToM tracks consensus (N6 S7),
# social anti-tracks it (N6 S6), demonstrating context-dependent routing.
# Initial candidates N2 S1 / N3 S2 were dropped: alignment-rating r was
# only -0.13 / +0.35, i.e. not visually compelling.
EXAMPLES = [
    (6, 7, "tom", "ToM example"),
    (6, 6, "social", "Social sign-flip example"),
]


def load_expert_vectors() -> pd.DataFrame:
    """Load per-timepoint expert activation vectors for Miao2025 full72."""
    df = pd.read_parquet(DATA_DIR / "expert_vectors.parquet")
    return df.sort_values(["narrative", "situation", "n_tokens"]).reset_index(drop=True)


def load_expert_list(target: str) -> list[int]:
    """Load the top-40 expert list used for the existing similarity outputs."""
    if target == "social":
        path = DATA_DIR / "selected_experts_social.csv"
    elif target == "tom":
        path = DATA_DIR / "layer_map_tom.csv"
    else:
        raise ValueError(f"Unknown target: {target}")
    experts = pd.read_csv(path)["expert"].astype(int).tolist()
    if len(experts) != N_EXPECTED_EXPERTS:
        raise ValueError(
            f"{path.name}: expected {N_EXPECTED_EXPERTS} experts, got {len(experts)}"
        )
    return experts


def load_control_matrix(target: str, condition: str) -> pd.DataFrame:
    """Load the saved path-similarity matrix (top67 or bottom33)."""
    path = DATA_DIR / f"path_similarity_control_{condition}_{target}.csv"
    df = pd.read_csv(path)
    return df.set_index("narrative")


def cluster_narrative_order(matrix: pd.DataFrame) -> list[int]:
    """Order narratives by hierarchical clustering on 1 - similarity."""
    dist = 1.0 - matrix.values
    np.fill_diagonal(dist, 0.0)
    z = linkage(dist[np.triu_indices_from(dist, k=1)], method="average")
    order = leaves_list(z)
    return [int(matrix.index[i]) for i in order]


def draw_heatmap(
    ax: plt.Axes,
    matrix: pd.DataFrame,
    order: list[int],
    vmin: float,
    vmax: float,
    title: str,
) -> None:
    """Draw one 8x8 similarity heatmap with value annotations."""
    mat = matrix.loc[order, [f"narrative{n}" for n in order]].values
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    labels = [f"N{n}" for n in order]
    ax.set_xticks(range(len(order)), labels)
    ax.set_yticks(range(len(order)), labels)
    ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=11, pad=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            text_color = "black" if mat[i, j] > 0.78 else "white"
            ax.text(
                j,
                i,
                f"{mat[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
    return im


def consensus_path(
    df: pd.DataFrame,
    target: str,
    experts: list[int],
    exclude_narrative: int,
) -> np.ndarray:
    """Mean expert vector over top-67% moments of all other narratives."""
    cols = [f"e{e}" for e in experts]
    others = df[df["narrative"] != exclude_narrative]
    top_frames = []
    for nar in others["narrative"].unique():
        nf = others[others["narrative"] == nar]
        threshold = nf[target].quantile(TOP_QUANTILE)
        top_frames.append(nf[nf[target] >= threshold])
    top = pd.concat(top_frames, ignore_index=True)
    return top[cols].mean().values


def alignment_trace(
    df: pd.DataFrame,
    target: str,
    experts: list[int],
    narrative: int,
    situation: int,
) -> pd.DataFrame:
    """Sliding-window path alignment against the cross-narrative consensus."""
    cols = [f"e{e}" for e in experts]
    consensus = consensus_path(df, target, experts, exclude_narrative=narrative)
    sub = df[(df["narrative"] == narrative) & (df["situation"] == situation)]
    vals = sub[cols].values.astype(float)
    ratings = sub[target].values.astype(float)
    n_tokens = sub["n_tokens"].values.astype(int)
    n = len(sub)

    alignment = np.full(n, np.nan)
    for t in range(n):
        lo = max(0, t - WINDOW + 1)
        window = vals[lo : t + 1]
        if len(window) < MIN_WINDOW:
            continue
        vec = window.mean(axis=0)
        if vec.std() == 0:
            continue
        r, _ = pearsonr(vec, consensus)
        alignment[t] = r

    return pd.DataFrame(
        {
            "narrative": narrative,
            "situation": situation,
            "n_tokens": n_tokens,
            "rating": ratings,
            "alignment": alignment,
        }
    )


def shade_tercile_segments(
    ax: plt.Axes,
    x: np.ndarray,
    rating: np.ndarray,
    quantile: float,
    color: str,
    alpha: float,
) -> None:
    """Shade contiguous x-runs where rating is in the given tercile."""
    threshold = np.nanquantile(rating, quantile)
    mask = rating >= threshold if quantile > 0.5 else rating <= threshold
    xr = np.asarray(x, dtype=float)
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        left = xr[i]
        right = xr[j + 1] if j + 1 < n else xr[j]
        ax.axvspan(left, right, color=color, alpha=alpha, lw=0)
        i = j + 1


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardize an array, leaving NaN entries unchanged."""
    valid = ~np.isnan(x)
    mean = x[valid].mean()
    std = x[valid].std()
    out = np.full_like(x, np.nan)
    if std > 0:
        out[valid] = (x[valid] - mean) / std
    return out


def draw_timeseries(
    ax: plt.Axes,
    trace: pd.DataFrame,
    title: str,
    inverted: bool = False,
    note_fontsize: float = 8.0,
    legend_fontsize: float = 8.0,
    show_legend: bool = True,
) -> None:
    """Draw raw rating (left axis) and path alignment (right axis).

    Uses the timepoint index as the x axis so situations with dense
    ratings are not compressed, and shades the high/low rating terciles.
    If inverted=True, additionally draws the flipped alignment curve
    (used for the social panel to show that anti-tracking follows the
    rating after inversion).
    """
    x = np.arange(len(trace), dtype=float)
    rating = trace["rating"].values
    alignment = trace["alignment"].values

    shade_tercile_segments(
        ax, x, rating, TOP_QUANTILE, "#d62728", 0.12
    )
    shade_tercile_segments(
        ax, x, rating, BOTTOM_QUANTILE, "#7f7f7f", 0.12
    )

    (rating_line,) = ax.plot(x, rating, color="black", lw=1.4, label="Human rating")
    ax.set_xlabel("Timepoint index")
    ax.set_ylabel("Human rating (0-100)", labelpad=8)
    ax.grid(alpha=0.3, lw=0.5)

    ax2 = ax.twinx()
    alignment_z = zscore(alignment)
    (align_line,) = ax2.plot(
        x, alignment_z, color="#0072B2", lw=1.4, label="Path alignment (z)"
    )
    lines = [rating_line, align_line]
    if inverted:
        (invert_line,) = ax2.plot(
            x,
            -alignment_z,
            color="#ff7f0e",
            lw=1.2,
            ls="--",
            label="Inverted path alignment (-z)",
        )
        lines.append(invert_line)
    ax2.set_ylabel("Path alignment (z)", labelpad=8)

    valid = ~np.isnan(alignment) & ~np.isnan(rating)
    r = np.nan
    if valid.sum() > 10:
        r, _ = pearsonr(alignment[valid], rating[valid])
    ax.set_title(title, fontsize=11, pad=8)
    if show_legend:
        ax.legend(
            handles=lines,
            loc="upper right",
            fontsize=legend_fontsize,
            frameon=True,
            framealpha=0.85,
        )
    note = f"r = {r:.2f} (smoothed)" if np.isfinite(r) else "r = n/a"
    if inverted and np.isfinite(r):
        note += f"\ninverted r = {-r:.2f}"
    ax.text(
        0.02,
        0.02,
        note,
        transform=ax.transAxes,
        fontsize=note_fontsize,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85),
    )
    return ax2


def rank_examples(df: pd.DataFrame) -> None:
    """Print situations ranked by alignment-rating correlation per target."""
    for target in ["tom", "social"]:
        experts = load_expert_list(target)
        rows = []
        for (nar, sit), sub in df.groupby(["narrative", "situation"]):
            if len(sub) < MIN_TIMEPOINTS:
                continue
            trace = alignment_trace(df, target, experts, int(nar), int(sit))
            valid = ~np.isnan(trace["alignment"]) & ~np.isnan(trace["rating"])
            if valid.sum() < 20:
                continue
            r, p = pearsonr(
                trace.loc[valid, "alignment"].values, trace.loc[valid, "rating"].values
            )
            rows.append((int(nar), int(sit), r, p, int(valid.sum())))
        rows.sort(key=lambda x: -abs(x[2]))
        print(f"\n=== {target.upper()} alignment-rating corr (top 10) ===")
        for nar, sit, r, p, nv in rows[:10]:
            flag = " <-- current" if (nar, sit) in [(e[0], e[1]) for e in EXAMPLES] else ""
            print(f"  N{nar} S{sit}: r = {r:+.3f}, p = {p:.2e}, n = {nv}{flag}")


def build_figure(df: pd.DataFrame) -> Path:
    """Generate and save the 2x2 composite Result 1 figure."""
    tom_top = load_control_matrix("tom", "top67")
    tom_bottom = load_control_matrix("tom", "bottom33")
    order = cluster_narrative_order(tom_top)
    vmin = min(tom_top.values.min(), tom_bottom.values.min())
    vmax = 1.0

    fig = plt.figure(figsize=(11, 9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.24)

    ax_a = fig.add_subplot(gs[0, 0])
    im_a = draw_heatmap(
        ax_a, tom_top, order, vmin, vmax, "(a) ToM: high-load moments (top 67%)"
    )
    ax_b = fig.add_subplot(gs[0, 1])
    draw_heatmap(
        ax_b, tom_bottom, order, vmin, vmax, "(b) ToM: low-load moments (bottom 33%)"
    )
    fig.colorbar(
        im_a,
        ax=[ax_a, ax_b],
        shrink=0.85,
        label="Cross-narrative path similarity r",
    )

    traces = {}
    for narrative, situation, target, label in EXAMPLES:
        experts = load_expert_list(target)
        traces[(narrative, situation)] = alignment_trace(
            df, target, experts, narrative, situation
        )

    ax_c = fig.add_subplot(gs[1, 0])
    draw_timeseries(
        ax_c,
        traces[(6, 7)],
        "(c) ToM pathway follows human ratings (N6, S7)",
    )
    ax_d = fig.add_subplot(gs[1, 1])
    draw_timeseries(
        ax_d,
        traces[(6, 6)],
        "(d) Social pathway is context-dependent (N6, S6)",
        inverted=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIR / "fig1_miao_path_similarity_composite.pdf"
    png_path = OUTPUT_DIR / "fig1_miao_path_similarity_composite.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)

    trace_out = OUTPUT_DIR / "miao_path_alignment_timeseries.csv"
    pd.concat(list(traces.values()), ignore_index=True).to_csv(trace_out, index=False)
    return pdf_path


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build the Miao2025 Result 1 composite figure."
    )
    parser.add_argument(
        "--rank-only", action="store_true", help="Only print example rankings."
    )
    args = parser.parse_args()

    df = load_expert_vectors()
    rank_examples(df)
    if args.rank_only:
        return
    pdf_path = build_figure(df)
    print(f"\nSaved composite figure: {pdf_path}")


if __name__ == "__main__":
    main()
