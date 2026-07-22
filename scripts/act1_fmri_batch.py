#!/usr/bin/env python3
"""Batch fMRI encoding across all UTS01 stories. Then group-level analysis + RSA."""
import sys, os, json, time, re
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm
from scipy.stats import ttest_1samp, spearmanr

from brainscope.act1.encoding import voxel_encoding, build_fir_features
from brainscope.act1.rsa import compute_rdm, rsa_analysis
from brainscope.act1.features import load_model
from brainscope.act1.config import DATA_DIR

NARRATIVES_DIR = DATA_DIR / "narratives"
RESULTS_DIR = DATA_DIR / "act1" / "encoding_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT = "UTS01"
TR = 2.0
N_VOXELS = 1000  # per story
N_STORIES_MAX = 20  # limit for time

# ── Find valid stories ──
bold_stories = set()
for ses_dir in sorted((NARRATIVES_DIR / f"sub-{SUBJECT}").glob("ses-*")):
    for f in ses_dir.glob("func/*_bold.nii.gz"):
        m = re.search(r'task-(\S+?)_bold', f.name)
        if m:
            bold_stories.add(m.group(1))

tg_dir = NARRATIVES_DIR / "derivatives" / "TextGrids"
tg_stories = {p.stem for p in tg_dir.glob("*.TextGrid")}

# Exclude localizers
localizer_patterns = ['Auditory', 'Category', 'Motor', 'wheretheressmoke']
stories = sorted(
    s for s in (bold_stories & tg_stories)
    if not any(pat in s for pat in localizer_patterns)
)
print(f"Found {len(stories)} narrative stories with both BOLD and TextGrid")
stories = stories[:N_STORIES_MAX]
print(f"Using {len(stories)} stories: {stories[:5]}...")


def parse_textgrid(path):
    with open(path) as f:
        text = f.read()
    word_match = re.search(r'name\s*=\s*"word"', text)
    if not word_match:
        return [], []
    start = word_match.end()
    intervals_match = re.search(r'intervals:\s*size\s*=\s*(\d+)', text[start:])
    if not intervals_match:
        return [], []
    block_start = start + intervals_match.end()
    pattern = (r'intervals\s*\[\d+\]:\s*\n\s*xmin\s*=\s*([\d.]+)\s*\n'
               r'\s*xmax\s*=\s*([\d.]+)\s*\n\s*text\s*=\s*"([^"]*)"')
    words, onsets = [], []
    for m in re.finditer(pattern, text[block_start:]):
        xmin = float(m.group(1))
        w = m.group(3).strip()
        if w and w != "sp":
            words.append(w)
            onsets.append(xmin)
    return words, onsets


def words_to_tr(words, onsets, per_word_feat, tr=2.0):
    n_trs = int(np.ceil(onsets[-1] / tr)) if onsets else 0
    if n_trs == 0:
        return np.zeros((0, per_word_feat.shape[1]), dtype=np.float32)
    tr_feat = np.zeros((n_trs, per_word_feat.shape[1]), dtype=np.float32)
    tr_count = np.zeros(n_trs, dtype=np.int32)
    for i, onset in enumerate(onsets):
        t = int(onset / tr)
        if t < n_trs:
            tr_feat[t] += per_word_feat[i]
            tr_count[t] += 1
    for t in range(n_trs):
        if tr_count[t] > 0:
            tr_feat[t] /= tr_count[t]
    return tr_feat


def extract_story_features(words, model, tokenizer, segment_size=64, stride=32):
    device = next(model.parameters()).device
    hdim = model.config.get_text_config().hidden_size
    n_words = len(words)
    segments, ranges = [], []
    for start in range(0, n_words, stride):
        end = min(start + segment_size, n_words)
        segments.append(" ".join(words[start:end]))
        ranges.append((start, end))
        if end >= n_words:
            break

    wf = np.zeros((n_words, hdim), dtype=np.float32)
    wc = np.zeros(n_words, dtype=np.int32)

    for bs in range(0, len(segments), 4):
        be = min(bs + 4, len(segments))
        encoded = tokenizer(segments[bs:be], return_tensors="pt", truncation=True,
                            max_length=segment_size + 20, padding=True)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            out = model(**encoded, output_hidden_states=True, return_dict=True)
        hs_all = out.hidden_states
        for j in range(be - bs):
            sw, ew = ranges[bs + j]
            al = (encoded["attention_mask"][j] == 1).sum().item()
            half = max(1, al // 2)
            seg_vec = torch.stack(
                [hs[j, al - half:al].float().mean(dim=0) for hs in hs_all[1:]],
                dim=0
            ).mean(dim=0).cpu().numpy()
            for wi in range(sw, ew):
                wf[wi] += seg_vec
                wc[wi] += 1
    for i in range(n_words):
        if wc[i] > 0:
            wf[i] /= wc[i]
    return wf


def load_bold_2d(subject, story):
    for ses_dir in sorted((NARRATIVES_DIR / f"sub-{subject}").glob("ses-*")):
        matches = list(ses_dir.glob(f"func/*task-{story}*_bold.nii.gz"))
        if matches:
            img = nib.load(str(matches[0]))
            data = img.get_fdata()
            mask_3d = (data[:, :, :, 0] != 0)
            n_vox = int(mask_3d.sum())
            n_trs = data.shape[3]
            bold = np.zeros((n_trs, n_vox), dtype=np.float32)
            for t in range(n_trs):
                bold[t] = data[:, :, :, t][mask_3d]
            return bold, mask_3d, img.affine
    return None, None, None


# ── Load model once ──
print("Loading Qwen model...")
tokenizer, model = load_model()
print(f"Model on {next(model.parameters()).device}")

# ── Process each story ──
per_story_r_maps = []
per_story_llm_rdm_vectors = []
story_names = []

for story in tqdm(stories, desc="stories"):
    try:
        tg_path = tg_dir / f"{story}.TextGrid"
        words, onsets = parse_textgrid(tg_path)
        if len(words) < 100:
            continue

        bold_2d, mask_3d, affine = load_bold_2d(SUBJECT, story)
        if bold_2d is None:
            continue

        print(f"  {story}: {len(words)} words, {bold_2d.shape[1]} voxels, {bold_2d.shape[0]} TRs")

        # LLM features
        wf = extract_story_features(words, model, tokenizer)
        tr_feat = words_to_tr(words, onsets, wf, TR)

        # Align
        n_trs = min(tr_feat.shape[0], bold_2d.shape[0])
        tr_feat = tr_feat[:n_trs]
        bold_2d = bold_2d[:n_trs]

        if n_trs < 30:
            continue

        # Sample voxels uniformly
        n_vox = min(N_VOXELS, bold_2d.shape[1])
        idx = np.linspace(0, bold_2d.shape[1] - 1, n_vox, dtype=int)
        bold_sample = bold_2d[:, idx]

        # Voxel-wise encoding
        result = voxel_encoding(
            tr_feat, bold_sample,
            delay_trs=[1, 2, 3, 4], alpha=100.0, cv=5,
            progress=False,
        )

        per_story_r_maps.append(result.r_map)
        story_names.append(story)

        # LLM RDM vector: mean hidden state across all TRs
        llm_mean = tr_feat.mean(axis=0)
        per_story_llm_rdm_vectors.append(llm_mean)

        # Free memory
        del bold_2d, bold_sample, wf, tr_feat, result

    except Exception as e:
        print(f"  SKIP {story}: {e}")

n_stories_done = len(story_names)
print(f"\nProcessed {n_stories_done}/{len(stories)} stories")

# ── Group-level analysis ──
if n_stories_done >= 2:
    # Stack r_maps per story: each is (n_voxels,)
    # For t-test, we need same voxel indices across stories
    # Since we sampled different voxels per story, use summary stats instead
    
    # Aggregate: mean and max r per story
    story_mean_r = np.array([rm[~np.isnan(rm)].mean() for rm in per_story_r_maps])
    story_max_r = np.array([np.nanmax(rm) for rm in per_story_r_maps])
    story_pos_frac = np.array([(rm > 0.05).mean() if not np.all(np.isnan(rm)) else 0 
                                for rm in per_story_r_maps])

    t_mean, p_mean = ttest_1samp(story_mean_r, 0.0)
    t_max, p_max = ttest_1samp(story_max_r, 0.0)

    print(f"\n=== Group-Level Results ({n_stories_done} stories) ===")
    print(f"Mean r across stories: {story_mean_r.mean():.4f} ± {story_mean_r.std():.4f}")
    print(f"  t({n_stories_done-1})={t_mean:.3f}, p={p_mean:.4f}")
    print(f"Max r across stories: {story_max_r.mean():.4f} ± {story_max_r.std():.4f}")
    print(f"  t({n_stories_done-1})={t_max:.3f}, p={p_max:.4f}")
    print(f"Fraction r>0.05: {story_pos_frac.mean():.3f} ± {story_pos_frac.std():.3f}")

    # ── RSA ──
    if n_stories_done >= 5:
        print(f"\n=== RSA ({n_stories_done} stories) ===")
        llm_features = np.array(per_story_llm_rdm_vectors)
        llm_rdm = compute_rdm(llm_features)
        print(f"LLM RDM shape: {llm_rdm.shape}")
        print(f"LLM RDM mean off-diagonal: {llm_rdm[np.triu_indices(n_stories_done, k=1)].mean():.4f}")
        
        # For fMRI RDM, use per-story mean BOLD pattern would need consistent voxels
        # For now, report LLM RDM structure
        print("(fMRI RDM requires consistent voxel space across stories — pending)")

    # Save
    np.savez_compressed(
        RESULTS_DIR / f"{SUBJECT}_group_results.npz",
        story_names=np.array(story_names),
        story_mean_r=story_mean_r,
        story_max_r=story_max_r,
        story_pos_frac=story_pos_frac,
        n_stories=n_stories_done,
    )
    print(f"\nSaved to {RESULTS_DIR / f'{SUBJECT}_group_results.npz'}")
