# Brain Regions Sankey — Visual Refinement Plan

## Goal
Make `brain_regions_sankey.pdf` more **discriminative** — the figure should
visually reveal individual expert selectivity (not just community block
membership), make negative-suppression experts stand out, and use color to
distinguish flow direction rather than collapsing everything to the source color.

## Decisions from discussion

1. **Per-expert pie-chart nodes** — Each expert is rendered as a small pie
   chart over its kept r-values (variable 1–31 dims). Slice angle ∝ |r|.
   Slice color ∝ dimension hue. Slice outline color signals sign (positive r
   = solid dim color, negative r = bright red ring or hatch).

2. **Dominant-dim negative marking** — When the expert's `pdim` (the
   dominant dim by |r|) has **negative r**, the pie gets a thicker red outer
   ring. Per the plan, this is the suppressive-expert case. Use the
   "pdim r < 0" criterion, NOT the noisy coarse `neg` flag (which is True for
   10239/10240 nodes and is meaningless for our purposes).

3. **Edge color interpolation** — Flow color blends source and target
   dominant colors (50/50). Currently the whole flow takes the source color
   only, so a community sending outflows into multiple communities looks
   uniformly colored and the destination is invisible.

4. **6 cognitive-category endpoint labels** — Add category-name annotations
   on the left (L00 side) and right (L39 side) of the figure. Each category
   label sits next to its primary block. No flow weight to/from them.

## Implementation outline

### File
- `src/brainscope/viz_sankey.py`

### Changes

1. **`build_community_blocks`** — preserve per-node `pdim` and `r` for pie
   rendering. Add helper `_node_pie_segments(node, expert_id)` returning a
   list of (theta_start, theta_end, dim, r_value, color).

2. **`draw_sankey`** — replace `ax.scatter` of single-color dots with a
   helper that draws one small matplotlib `Wedge` per expert. For negative
   dominant-dim experts, add a red outer ring.

3. **Flow color** — change `color = blocks_per_layer[L][fi]["color"]` to a
   blend with target block color in `compute_block_flows` (or in the render
   loop using `matplotlib.colors.to_rgb` + linear blend).

4. **Category endpoint labels** — at left (x≈0.04) and right (x≈0.96), draw
   the 6 category names vertically distributed, one label per cognitive
   category, positioned at the y-center of that category's primary block in
   L00 and L39.

### Risks and limits

- **10,240 pie charts is heavy**: even at 0.0025 axes-units diameter, that's
  ~30 px each in the PDF. Test render once before optimizing. If too slow,
  fall back to a hybrid: pie charts only for high-|r| experts, dots for low.
- **Edge-color interpolation is a perception choice**, not a fix; it may
  visually wash out strong single-community flows. Verify it improves
  readability.
- **Endpoint labels** sit OUTSIDE the Sankey body. Need to ensure tight bbox
  doesn't crop them.

### Acceptance

- Re-rendered PDF shows pie-chart nodes (discriminative, variable slice pattern).
- Negative-dominant experts are visually distinct (red ring or similar).
- Flow ribbons are color-blended between source and target.
- Six category labels appear at both L00 and L39 sides.
- The figure still fits in A4 portrait (297×420 mm).
- Render completes in <60s and produces a PDF <15 MB.