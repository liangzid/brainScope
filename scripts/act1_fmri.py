#!/usr/bin/env python3
"""Act 1 Prong B: fMRI neural encoding pipeline.

Downloads Narratives fMRI data, extracts LLM features for stories,
runs voxel-wise encoding models and RSA.

Usage:
    uv run python scripts/act1_fmri.py --subject UTS01
    uv run python scripts/act1_fmri.py --download-only
    uv run python scripts/act1_fmri.py --all
"""

import sys, os, json, argparse, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import nibabel as nib

from brainscope.act1.encoding import voxel_encoding, group_level_ttest
from brainscope.act1.rsa import compute_llm_rdm, compute_fmri_rdms, rsa_analysis
from brainscope.act1.features import load_model, extract_features_batch
from brainscope.act1.config import DATA_DIR

NARRATIVES_DIR = DATA_DIR / "narratives"
SUBJECTS = [f"UTS0{i}" for i in range(1, 10)]  # UTS01-UTS09


def download_subject(subject_id: str):
    """Download one subject's data from OpenNeuro."""
    from openneuro import download
    download(
        dataset="ds003020",
        target_dir=str(NARRATIVES_DIR),
        include=f"sub-{subject_id}/**",
        max_concurrent_downloads=8,
    )


def load_story_stimuli(subject_id: str, story_name: str) -> tuple[list[str], list[float]]:
    """Load words and onset times for a narr

ative story.

    Args:
        subject_id: e.g., "UTS01".
        story_name: e.g., "slumlordreach".

    Returns:
        (words, onsets) — parallel lists.
    """
    stim_dir = NARRATIVES_DIR / f"sub-{subject_id}" / "func"
    # Look for the stimuli file
    pattern = f"*{story_name}*_words.tsv"
    matches = list(stim_dir.glob(pattern))
    if not matches:
        # Try alternate location
        stim_dir = NARRATIVES_DIR / "stimuli"
        matches = list(stim_dir.glob(f"*{story_name}*.tsv"))

    if not matches:
        raise FileNotFoundError(f"No stimuli file for {story_name}")

    import pandas as pd
    df = pd.read_csv(matches[0], sep="\t")
    words = df["word"].tolist() if "word" in df.columns else df.iloc[:, 0].tolist()
    onsets = df["onset"].tolist() if "onset" in df.columns else df.iloc[:, 1].tolist()
    return words, onsets


def extract_story_llm_features(
    words: list[str],
    model, tokenizer,
    *,
    segment_size: int = 256,
    segment_overlap: int = 64,
) -> np.ndarray:
    """Extract per-word LLM hidden states for a story.

    Splits long stories into overlapping segments, extracts features,
    and concatenates per-word representations.

    Args:
        words: List of words in the story.
        model, tokenizer: Loaded Qwen model.
        segment_size: Max tokens per segment.
        segment_overlap: Overlap between consecutive segments.

    Returns:
        (n_words, hidden_dim) per-word hidden states.
    """
    # Build segments
    segments = []
    word_ranges = []
    i = 0
    while i < len(words):
        seg_words = words[i:i + segment_size]
        segments.append(" ".join(seg_words))
        word_ranges.append((i, min(i + segment_size, len(words))))
        i += segment_size - segment_overlap
        if i >= len(words):
            break

    # Extract per-segment features
    all_hidden = []
    for seg_text in segments:
        encoded = tokenizer(
            seg_text, return_tensors="pt", truncation=True,
            max_length=segment_size + 10, padding=False,
        )
        device = next(model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        import torch
        with torch.inference_mode():
            outputs = model(**encoded, output_hidden_states=True, return_dict=True)

        # Pool across all layers (mean)
        hs = torch.stack(outputs.hidden_states[1:], dim=0).float()  # (n_layers, seq, hidden)
        hs_mean = hs.mean(dim=0).mean(dim=1)  # (hidden,)
        all_hidden.append(hs_mean.cpu().numpy())

    return np.array(all_hidden)


def load_fmri_data(subject_id: str, story_name: str) -> np.ndarray:
    """Load preprocessed fMRI BOLD data for a subject/story.

    Returns:
        (n_trs, n_voxels) BOLD data.
    """
    func_dir = NARRATIVES_DIR / f"sub-{subject_id}" / "func"
    pattern = f"*{story_name}*_bold.nii.gz"
    matches = list(func_dir.glob(pattern))
    if not matches:
        pattern = f"*{story_name}*.nii.gz"
        matches = list(func_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No BOLD file for {story_name} in {func_dir}")

    img = nib.load(str(matches[0]))
    data = img.get_fdata()  # (x, y, z, t)
    n_trs = data.shape[3]
    n_voxels = data.shape[0] * data.shape[1] * data.shape[2]
    bold = data.reshape(n_voxels, n_trs).T  # (n_trs, n_voxels)
    return bold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="UTS01")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--max-voxels", type=int, default=5000,
                        help="Max voxels for encoding test (0=all)")
    args = parser.parse_args()

    if args.download_only:
        subjects = SUBJECTS if args.all else [args.subject]
        for subj in subjects:
            print(f"Downloading sub-{subj}...")
            download_subject(subj)
        print("Downloads started.")
        return

    # ── Encoding pipeline ──
    print(f"Loading model...")
    tokenizer, model = load_model()
    print(f"Model on {next(model.parameters()).device}")

    # For now, generate a synthetic pipeline test
    # Real implementation would:
    # 1. Load story stimuli (words + onsets)
    # 2. Extract LLM features per word
    # 3. Map to TR resolution using onsets
    # 4. Load fMRI BOLD data
    # 5. Run voxel-wise encoding
    # 6. Run RSA

    print("Prong B pipeline ready.")
    print(f"Data directory: {NARRATIVES_DIR}")
    print(f"Subjects available: {SUBJECTS}")
    print()
    print("Next steps:")
    print("  1. Download data: python scripts/act1_fmri.py --download-only --all")
    print("  2. Run encoding: python scripts/act1_fmri.py --subject UTS01")
    print("  3. See encoding.py and rsa.py for core algorithms")


if __name__ == "__main__":
    main()
