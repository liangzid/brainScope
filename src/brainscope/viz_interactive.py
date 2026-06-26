"""Interactive brain region visualization tool.

Uses matplotlib with interactive backend for:
- P1: Sample playback animation (worm trails through layers)
- P2: Hover highlighting of brain regions
- P3: Layer drill-down (click to expand)

Usage:
    python -m src.brainscope.viz_interactive
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")  # interactive backend
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.animation import FuncAnimation

DATA_DIR = Path(os.path.expanduser("~/data_brainScope/atlas"))
GRAPH_FILE = DATA_DIR / "brain_graph.json"
COOC_FILE = DATA_DIR / "cooccurrence.npz"
ROUTING_DIR = Path(os.path.expanduser("~/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full"))

N_LAYERS = 40
N_EXPERTS = 256


class BrainRegionViewer:
    def __init__(self):
        with open(GRAPH_FILE) as f:
            self.graph = json.load(f)
        self.meta = self.graph["metadata"]
        self.nodes = self.graph["nodes"]
        self.cat_order = self.meta["categories"]
        self.cat_colors = self.meta["category_colors"]

        # Load co-occurrence for edge weights
        self.cooc = np.load(COOC_FILE)
        self.global_cooc = self.cooc["global"]

        # Sort nodes
        self.sorted_nodes = self._sort_nodes()

        # Build node positions
        self.node_ys, self.expert_to_y = self._build_layout()

        # Edge list (top edges)
        self.edges = self._build_edges(pct=99.5)

        # Compute node colors (RGB tuples)
        self.node_colors = self._compute_node_colors()

        # Animation state
        self.worm_trails = []  # list of (layer, expert, alpha)
        self.current_sample = None
        self.current_token = 0
        self.anim_running = False

        # Setup figure
        self.fig, self.ax = plt.subplots(figsize=(16, 10))
        self.fig.canvas.manager.set_window_title("BrainScope — MoE Brain Regions")
        self._draw()

    def _sort_nodes(self):
        sorted_nodes = []
        for L, layer_nodes in enumerate(self.nodes):
            sorted_layer = sorted(layer_nodes, key=lambda n: (
                self.cat_order.index(n["pcat"]) if n["pcat"] in self.cat_order else 99,
                n["pcomm"],
            ))
            sorted_nodes.append(sorted_layer)
        return sorted_nodes

    def _build_layout(self):
        node_ys = []
        expert_to_y = [{} for _ in range(N_LAYERS)]
        for L, layer_nodes in enumerate(self.sorted_nodes):
            ys = np.linspace(0.02, 0.98, N_EXPERTS)[::-1]
            node_ys.append(ys)
            for i, node in enumerate(layer_nodes):
                expert_to_y[L][node["e"]] = ys[i]
        return node_ys, expert_to_y

    def _build_edges(self, pct=99.5):
        all_weights = self.global_cooc[self.global_cooc > 0]
        threshold = np.percentile(all_weights, pct)
        edges = []
        for L in range(N_LAYERS - 1):
            mat = self.global_cooc[L]
            rows, cols = np.where(mat >= threshold)
            for i, j in zip(rows, cols):
                i, j = int(i), int(j)
                weight = float(mat[i, j])
                y0 = self.expert_to_y[L].get(i)
                y1 = self.expert_to_y[L + 1].get(j)
                if y0 is not None and y1 is not None:
                    edges.append((L, y0, L + 1, y1, weight))
        return edges

    def _compute_node_colors(self):
        import matplotlib.colors as mcolors
        colors = []
        for L, layer_nodes in enumerate(self.sorted_nodes):
            layer_colors = []
            for node in layer_nodes:
                hex_c = self.cat_colors.get(node["pcat"], "#888888")
                rgb = mcolors.hex2color(hex_c)
                layer_colors.append(rgb)
            colors.append(layer_colors)
        return colors

    def _draw(self):
        self.ax.clear()
        self.ax.set_xlim(-0.02, 1.02)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")

        n_layers = N_LAYERS
        x_positions = np.linspace(0.05, 0.95, n_layers)

        # Draw edges
        max_w = max(e[4] for e in self.edges) if self.edges else 1.0
        segments = []
        edge_alphas = []
        edge_colors = []
        for L, y0, L1, y1, weight in self.edges:
            x0 = x_positions[L]
            x1 = x_positions[L1]
            cx = (x0 + x1) / 2
            t = np.linspace(0, 1, 15)
            bx = (1-t)**3*x0 + 3*(1-t)**2*t*cx + 3*(1-t)*t**2*cx + t**3*x1
            by = (1-t)**3*y0 + 3*(1-t)**2*t*y0 + 3*(1-t)*t**2*y1 + t**3*y1
            segments.append(np.column_stack([bx, by]))
            alpha = 0.05 + 0.2 * (np.log1p(weight) / np.log1p(max_w))
            edge_alphas.append(alpha)
            # Color from source layer
            edge_colors.append((0.5, 0.5, 0.5, alpha))

        if segments:
            lc = LineCollection(segments, colors=edge_colors, linewidths=0.5, alpha=0.4)
            self.ax.add_collection(lc)

        # Draw node strips
        node_w = (x_positions[1] - x_positions[0]) * 0.4
        for L, layer_nodes in enumerate(self.sorted_nodes):
            x = x_positions[L]
            ys = self.node_ys[L]
            dy = 0.0008
            for i, node in enumerate(layer_nodes):
                y = ys[i]
                color = self.node_colors[L][i]
                alpha = 0.6
                if node.get("neg"):
                    rect = Rectangle((x - node_w, y - dy), node_w * 2, dy * 2,
                                     facecolor=color, edgecolor="black",
                                     linewidth=0.2, alpha=alpha)
                else:
                    rect = Rectangle((x - node_w, y - dy), node_w * 2, dy * 2,
                                     facecolor=color, edgecolor="none", alpha=alpha)
                self.ax.add_patch(rect)

        # Worm trails
        for L, e, alpha in self.worm_trails:
            x = x_positions[L]
            y = self.expert_to_y[L].get(e)
            if y is not None:
                self.ax.add_patch(Rectangle(
                    (x - node_w * 2, y - dy * 1.5), node_w * 4, dy * 3,
                    facecolor="yellow", edgecolor="orange",
                    linewidth=0.5, alpha=min(alpha, 0.9),
                ))

        # Category labels
        for i, cat in enumerate(self.cat_order):
            y = 0.98 - i * 0.15
            self.ax.text(-0.01, y, cat.replace("_", "\n"), transform=self.ax.transAxes,
                         ha="right", va="center", fontsize=7, fontweight="bold",
                         color=self.cat_colors[cat])
            self.ax.text(1.01, y, cat.replace("_", "\n"), transform=self.ax.transAxes,
                         ha="left", va="center", fontsize=7, fontweight="bold",
                         color=self.cat_colors[cat])

        # Layer labels
        for L in range(0, N_LAYERS, 5):
            x = x_positions[L]
            self.ax.text(x, 1.005, f"L{L:02d}", transform=self.ax.transAxes,
                         ha="center", va="bottom", fontsize=5, color="gray")

        # Title
        self.ax.set_title(
            "MoE Brain Regions — Qwen3.6-35B-A3B | Click layer to drill down | Press 'p' to play samples",
            fontsize=9, fontweight="bold",
        )

        # Sample info
        if self.current_sample:
            self.ax.text(0.5, -0.02, f"Sample: {self.current_sample['uid'][:30]}... | Token: {self.current_token}",
                         transform=self.ax.transAxes, ha="center", fontsize=6, color="gray")

        self.fig.canvas.draw_idle()

    def play_sample(self, cat="social_cognition"):
        """Load and animate the top sample for a category."""
        top_samples = self.meta.get("top_samples", {})
        sample_info = top_samples.get(cat)
        if not sample_info:
            print(f"No sample for {cat}")
            return

        uid = sample_info["uid"]
        fpath = ROUTING_DIR / f"{uid}.routing.parquet"
        if not fpath.exists():
            print(f"Routing file not found: {fpath}")
            return

        print(f"Loading {uid}...")
        df = pd.read_parquet(fpath, columns=["layer", "token_index", "top_expert_ids"])
        n_tokens = df["token_index"].nunique()
        print(f"  {n_tokens} tokens")

        self.current_sample = sample_info
        self.current_token = 0
        self.df = df
        self.worm_trails = []

        def animate(frame):
            token_idx = frame % n_tokens
            self.current_token = token_idx
            token_df = df[df["token_index"] == token_idx]

            # Add new worm entries
            for _, row in token_df.iterrows():
                L = int(row["layer"])
                for e in row["top_expert_ids"]:
                    self.worm_trails.append((L, int(e), 1.0))

            # Fade old entries
            new_trails = []
            for L, e, alpha in self.worm_trails:
                alpha -= 0.03  # fade rate
                if alpha > 0.05:
                    new_trails.append((L, e, alpha))
            self.worm_trails = new_trails[-300:]  # keep last 300 entries

            self._draw()

        self.anim = FuncAnimation(
            self.fig, animate, frames=n_tokens * 3,  # play 3 times
            interval=50, repeat=False, blit=False,
        )
        self.anim_running = True
        print("Animation started. Close window or wait for completion.")

    def on_key(self, event):
        if event.key == "p":
            self.play_sample("social_cognition")
        elif event.key == "t":
            self.play_sample("theory_of_mind")
        elif event.key == "e":
            self.play_sample("emotion")
        elif event.key == "m":
            self.play_sample("moral_judgment")
        elif event.key == "n":
            self.play_sample("narrative_structure")
        elif event.key == "k":
            self.play_sample("epistemic")
        elif event.key == "c":
            self.worm_trails = []
            self.current_sample = None
            self._draw()
        elif event.key == "q":
            plt.close(self.fig)

    def on_click(self, event):
        """Layer drill-down: click near a layer column to expand it."""
        if event.xdata is None or event.ydata is None:
            return
        x_positions = np.linspace(0.05, 0.95, N_LAYERS)
        # Find nearest layer
        distances = np.abs(x_positions - event.xdata)
        nearest_L = np.argmin(distances)
        if distances[nearest_L] < 0.01:
            print(f"Clicked layer L{nearest_L:02d}")
            # Toggle zoom for this layer
            self._draw_layer_detail(nearest_L)

    def _draw_layer_detail(self, L):
        """Show a detail view of one layer."""
        detail_fig, detail_ax = plt.subplots(figsize=(6, 10))
        detail_fig.canvas.manager.set_window_title(f"BrainScope — Layer L{L:02d} Detail")

        layer_nodes = self.sorted_nodes[L]
        ys = np.linspace(0.02, 0.98, N_EXPERTS)[::-1]

        for i, node in enumerate(layer_nodes):
            y = ys[i]
            color = self.cat_colors.get(node["pcat"], "#888888")
            detail_ax.add_patch(Rectangle((0.2, y - 0.002), 0.6, 0.004,
                                          facecolor=color, edgecolor="none", alpha=0.8))

            # Label: show dominant dimension
            pdim = node.get("pdim", "")[:15]
            detail_ax.text(0.85, y, f"E{node['e']:03d} {pdim}",
                           fontsize=3, va="center", color="gray")

        detail_ax.set_xlim(0, 1.2)
        detail_ax.set_ylim(0, 1)
        detail_ax.axis("off")
        detail_ax.set_title(f"Layer L{L:02d} — 256 Experts by Community", fontsize=10)
        detail_fig.show()

    def run(self):
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        print("\n=== BrainScope Interactive Viewer ===")
        print("Keys:")
        print("  p — Play social_cognition sample")
        print("  t — Play theory_of_mind sample")
        print("  e — Play emotion sample")
        print("  m — Play moral_judgment sample")
        print("  n — Play narrative_structure sample")
        print("  k — Play epistemic sample")
        print("  c — Clear trails")
        print("  q — Quit")
        print("  Click near a layer column → drill down")
        print("======================================\n")
        plt.show()


def main():
    viewer = BrainRegionViewer()
    viewer.run()


if __name__ == "__main__":
    main()
