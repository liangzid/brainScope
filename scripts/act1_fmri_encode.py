#!/usr/bin/env python3
"""Complete fMRI encoding pipeline for a single subject-story pair.

Usage:
    uv run python scripts/act1_fmri_encode.py --subject UTS01 --story adventuresinsayingyes
"""

import sys, os, re, argparse, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

from brainscope.act1.encoding import voxel_encoding
from brainscope.act1.features import load_model
from brainscope.act1.config import DATA_DIR, N_LAYERS

NARRATIVES_DIR = DATA_DIR / "narratives"


def parse_textgrid(path: str | Path) -> tuple[list[str], list[float]]:
    """Extract words and onset times from Praat TextGrid."""
    with open(path) as f:
        text = f.read()

    import re
    # Find word tier
    word_match = re.search(r'name\s*=\s*"word"', text)
    if not word_match:
        return [], []

    start = word_match.end()
    intervals_match = re.search(r'intervals:\s*size\s*=\s*(\d+)', text[start:])
    if not intervals_match:
        return [], []

    block_start = start + intervals_match.end()
    pattern = (
        r'intervals\s*\[\d+\]:\s*\n'
        r'\s*xmin\s*=\s*([\d.]+)\s*\n'
        r'\s*xmax\s*=\s*([\d.]+)\s*\n'
        r'\s*text\s*=\s*"([^"]*)"'
    )
    words, onsets = [], []
    for m in re.finditer(pattern, text[block_start:]):
        xmin = float(m.group(1))
        word_text = m.group(3).strip()
        if word_text and word_text != "sp":
            words.append(word_text)
            onsets.append(xmin)
    return words, onsets


def words_to_tr_features(
    words: list[str],
    onsets: list[float],
    per_word_features: np.ndarray,  # (n_words, hidden_dim)
    tr: float = 2.0,
) -> np.ndarray:
    """Map per-word features to TR resolution by averaging within TR bins.

    Args:
        words: List of words.
        onsets: Per-word onset times in seconds.
        per_word_features: (n_words, hidden_dim) LLM features.
        tr: TR duration in seconds.

    Returns:
        (n_trs, hidden_dim) per-TR feature matrix.
    """
    n_trs = int(np.ceil(onsets[-1] / tr)) if onsets else 0
    if n_trs == 0:
        return np.zeros((0, per_word_features.shape[1]), dtype=np.float32)

    tr_features = np.zeros((n_trs, per_word_features.shape[1]), dtype=np.float32)
    tr_counts = np.zeros(n_trs, dtype=np.int32)

    for i, onset in enumerate(onsets):
        tr_idx = int(onset / tr)
        if tr_idx < n_trs:
            tr_features[tr_idx] += per_word_features[i]
            tr_counts[tr_idx] += 1

    # Average within TR
    for t in range(n_trs):
        if tr_counts[t] > 0:
            tr_features[t] /= tr_counts[t]

    return tr_features


def extract_story_features(
    words: list[str],
    model, tokenizer,
    *,
    segment_size: int = 64,
    segment_stride: int = 32,
    batch_size: int = 8,
    layer_pooling: str = "mean",
) -> np.ndarray:
    """Extract per-word Qwen hidden states for a story.

    Splits the story into overlapping segments, extracts hidden states
    for each token, and maps back to words using alignment.

    Uses mean pooling across all 40 layers to produce one vector per word.

    Args:
        words: Story words.
        model, tokenizer: Loaded Qwen model.
        segment_size: Max words per segment.
        segment_stride: Words to advance per segment.
        batch_size: Forward pass batch size.
        layer_pooling: "mean" (all layers) or "last".

    Returns:
        (n_words, hidden_dim) per-word feature matrix.
    """
    device = next(model.parameters()).device
    hidden_dim = model.config.get_text_config().hidden_size
    n_words = len(words)

    # Build segments
    segments = []
    word_ranges = []
    for start in range(0, n_words, segment_stride):
        end = min(start + segment_size, n_words)
        seg_text = " ".join(words[start:end])
        segments.append(seg_text)
        word_ranges.append((start, end))
        if end >= n_words:
            break

    # Per-word accumulator
    word_features = np.zeros((n_words, hidden_dim), dtype=np.float32)
    word_counts = np.zeros(n_words, dtype=np.int32)

    for batch_start in tqdm(range(0, len(segments), batch_size), desc="extract llm"):
        batch_end = min(batch_start + batch_size, len(segments))
        batch_texts = segments[batch_start:batch_end]
        batch_ranges = word_ranges[batch_start:batch_end]

        encoded = tokenizer(
            batch_texts, return_tensors="pt", truncation=True,
            max_length=segment_size + 20, padding=True,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = model(**encoded, output_hidden_states=True, return_dict=True)

        # hidden_states: tuple of (n_layers+1), each (batch, seq, hidden)
        hs_all = outputs.hidden_states
        batch_sz = encoded["input_ids"].shape[0]

        for j in range(batch_sz):
            start_w, end_w = batch_ranges[j]
            n_seg_words = end_w - start_w

            # Get actual token count (non-pad)
            actual_len = (encoded["attention_mask"][j] == 1).sum().item()

            # Pool across layers: mean over all 40 layers at last token
            # For per-word mapping, we use a simpler approach:
            # mean-pool the last 50% of tokens as a segment representation
            # and assign to all words in the segment
            half_len = max(1, actual_len // 2)
            seg_repr = torch.stack([hs[j, actual_len - half_len:actual_len].float().mean(dim=0)
                                     for hs in hs_all[1:]], dim=0)  # (n_layers, hidden)
            seg_vec = seg_repr.mean(dim=0).cpu().numpy()  # (hidden,)

            # Assign to each word in the segment
            for w_idx in range(start_w, end_w):
                word_features[w_idx] += seg_vec
                word_counts[w_idx] += 1

    # Average across segments
    for i in range(n_words):
        if word_counts[i] > 0:
            word_features[i] /= word_counts[i]

    return word_features


def load_bold(subject: str, story: str) -> tuple[np.ndarray, np.ndarray]:
    """Load BOLD data and brain mask for a subject/story.

    Returns:
        (bold_2d, mask) where bold_2d is (n_trs, n_voxels_in_mask)
        and mask is the 3D boolean mask.
    """
    func_dir = NARRATIVES_DIR / f"sub-{subject}"
    # Find the session dir containing this story
    bold_path = None
    for ses_dir in sorted(func_dir.glob("ses-*")):
        pattern = f"*task-{story}*_bold.nii.gz"
        matches = list(ses_dir.glob(f"func/{pattern}"))
        if matches:
            bold_path = matches[0]
            break

    if bold_path is None:
        raise FileNotFoundError(f"No BOLD for {story} in {func_dir}")

    img = nib.load(str(bold_path))
    data = img.get_fdata()  # (x, y, z, t)

    # Brain mask: non-zero in first TR
    mask_3d = (data[:, :, :, 0] != 0)
    n_voxels = int(mask_3d.sum())
    n_trs = data.shape[3]

    bold_2d = np.zeros((n_trs, n_voxels), dtype=np.float32)
    for t in range(n_trs):
        bold_2d[t] = data[:, :, :, t][mask_3d]

    return bold_2d, mask_3d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="UTS01")
    parser.add_argument("--story", default="adventuresinsayingyes")
    parser.add_argument("--max-voxels", type=int, default=2000,
                        help="Max voxels for encoding (0=all)")
    parser.add_argument("--tr", type=float, default=2.0)
    args = parser.parse_args()

    # ── 1. Parse stimuli ──
    grid_path = NARRATIVES_DIR / "derivatives" / "TextGrids" / f"{args.story}.TextGrid"
    if not grid_path.exists():
        print(f"No TextGrid for {args.story}, trying alternate names...")
        alts = list((NARRATIVES_DIR / "derivatives" / "TextGrids").glob(f"*{args.story[:8]}*"))
        if alts:
            grid_path = alts[0]
            print(f"  Using: {grid_path.name}")
        else:
            raise FileNotFoundError(f"No TextGrid found for {args.story}")

    words, onsets = parse_textgrid(grid_path)
    print(f"Story: {args.story}, Words: {len(words)}, Duration: {onsets[-1]:.0f}s")

    # ── 2. Extract LLM features ──
    print("Loading model...")
    tokenizer, model = load_model()
    print(f"Model on {next(model.parameters()).device}")

    t0 = time.time()
    word_features = extract_story_features(words, model, tokenizer)
    print(f"LLM features: {word_features.shape} ({time.time()-t0:.0f}s)")

    # ── 3. Map to TR resolution ──
    tr_features = words_to_tr_features(words, onsets, word_features, tr=args.tr)
    n_trs_expected = int(np.ceil(onsets[-1] / args.tr))
    print(f"TR features: {tr_features.shape} (expected {n_trs_expected} TRs)")

    # ── 4. Load BOLD ──
    bold_2d, mask_3d = load_bold(args.subject, args.story)
    print(f"BOLD: {bold_2d.shape}")

    # Align TR counts
    n_trs = min(tr_features.shape[0], bold_2d.shape[0])
    tr_features = tr_features[:n_trs]
    bold_2d = bold_2d[:n_trs]

    # ── 5. Voxel-wise encoding ──
    n_voxels = bold_2d.shape[1]
    max_vox = args.max_voxels if args.max_voxels > 0 else n_voxels
    if max_vox < n_voxels:
        print(f"Using {max_vox}/{n_voxels} voxels (limit)")
        bold_2d = bold_2d[:, :max_vox]

    print(f"Running encoding: {n_trs} TRs × {bold_2d.shape[1]} voxels...")
    t0 = time.time()
    result = voxel_encoding(
        tr_features, bold_2d,
        delay_trs=[1, 2, 3, 4], alpha=100.0, cv=5,
        max_voxels=None, progress=True,
    )
    elapsed = time.time() - t0
    print(f"Encoding done in {elapsed:.0f}s")

    # ── 6. Report ──
    r_vals = result.r_map[~np.isnan(result.r_map)]
    print(f"\n=== Results for {args.subject}/{args.story} ===")
    print(f"Voxels encoded: {result.n_voxels}")
    print(f"Mean r: {r_vals.mean():.4f}")
    print(f"Max r: {r_vals.max():.4f}")
    print(f"Min r: {r_vals.min():.4f}")
    print(f"r > 0.05: {(r_vals > 0.05).sum()} voxels ({(r_vals > 0.05).mean()*100:.1f}%)")
    print(f"r > 0.10: {(r_vals > 0.10).sum()} voxels ({(r_vals > 0.10).mean()*100:.1f}%)")

    # Save
    out_dir = DATA_DIR / "act1" / "encoding_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{args.subject}_{args.story}_encoding.npz",
        r_map=result.r_map,
        n_voxels=result.n_voxels,
        n_timepoints=result.n_timepoints,
    )
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
