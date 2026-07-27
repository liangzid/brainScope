#!/usr/bin/env python3
"""Complete Prong B: voxel-wise fMRI encoding with vectorized Ridge.

Caches LLM features per story (shared across subjects), then runs
voxel-wise ridge encoding per subject×story pair. Uses core stories
common to all 8 subjects for group-level analysis.

Usage:
    uv run python scripts/act1_fmri_batch.py
    uv run python scripts/act1_fmri_batch.py --core-only  # 25 common stories
"""
import sys, os, re, json, argparse
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import nibabel as nib
import torch
from scipy.stats import ttest_1samp, pearsonr
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from brainscope.act1.features import load_model
from brainscope.act1.config import DATA_DIR

ND = DATA_DIR / "narratives"
FEAT_DIR = DATA_DIR / "story_features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
RD = DATA_DIR / "encoding_results"
RD.mkdir(parents=True, exist_ok=True)

TR = 2.0
FIR_LAGS = [1, 2, 3, 4]
N_VOXELS = 500
LOCALIZERS = ['auditory', 'category', 'motor', 'wheretheressmoke']
DEVICE = None
HIDDEN_DIM = 2048


def parse_textgrid(path):
    with open(path) as f:
        text = f.read()
    # Format 2: numeric tier
    words, onsets = [], []
    for m in re.finditer(r'^2\s+([\d.]+)\s+([\d.]+)\s*\n"(.+?)"', text,
                         re.MULTILINE):
        w = m.group(3).strip()
        if w and w not in ('sp', 'sil', '{NS}', '') and not w.startswith('{'):
            words.append(w)
            onsets.append(float(m.group(1)))
    if len(words) >= 5:
        return words, onsets
    # Format 1: intervals[N]
    for m in re.finditer(r'intervals \[\d+\]:\s*\n\s*xmin = ([\d.]+)\s*\n'
                         r'\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"', text):
        w = m.group(3).strip()
        if w and not w.startswith('sp') and not w.startswith('sil'):
            words.append(w)
            onsets.append(float(m.group(1)))
    return words, onsets


def extract_features(tokenizer, model, story):
    """Extract per-word LLM features, cache to disk."""
    feat_path = FEAT_DIR / f"{story}_features.npy"
    tr_path = FEAT_DIR / f"{story}_tr_features.npy"
    if feat_path.exists() and tr_path.exists():
        return
    tg_path = ND / "derivatives" / "TextGrids" / f"{story}.TextGrid"
    words, onsets = parse_textgrid(tg_path)
    if len(words) < 10:
        return
    seg_sz, stride = 64, 32
    wf = np.zeros((len(words), HIDDEN_DIM), dtype=np.float32)
    wc = np.zeros(len(words), dtype=np.float32)
    batches, indices = [], []
    for start in range(0, len(words), stride):
        end = min(start + seg_sz, len(words))
        batches.append(" ".join(words[start:end]))
        indices.append((start, end))
    for b0 in range(0, len(batches), 4):
        be = min(b0 + 4, len(batches))
        batch = batches[b0:be]
        enc = tokenizer(batch, return_tensors="pt", truncation=True,
                        max_length=512, padding=True)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        for j in range(len(batch)):
            si = b0 + j
            ss, se = indices[si]
            attn = enc["attention_mask"][j]
            nt = int(attn.sum().item())
            feat = np.zeros(HIDDEN_DIM, dtype=np.float32)
            for l in range(1, len(out.hidden_states)):
                feat += out.hidden_states[l][j, :nt].float().mean(dim=0).cpu().numpy()
            feat /= (len(out.hidden_states) - 1)
            wf[ss:se] += feat
            wc[ss:se] += 1
    wf[wc > 0] /= wc[wc > 0, None]
    last_t = onsets[-1]
    n_trs = max(1, int(np.ceil(last_t / TR)))
    tf = np.zeros((n_trs, HIDDEN_DIM), dtype=np.float32)
    tc = np.zeros(n_trs, dtype=np.float32)
    for wi, onset in enumerate(onsets):
        ti = int(onset / TR)
        if ti < n_trs:
            tf[ti] += wf[wi]
            tc[ti] += 1
    mask = tc > 0
    tf[mask] /= tc[mask, None]
    np.save(feat_path, wf)
    np.save(tr_path, tf)


def encode_story(bold_path, story, n_voxels=N_VOXELS):
    """Voxel-wise ridge encoding, vectorized."""
    tf = np.load(FEAT_DIR / f"{story}_tr_features.npy")
    n_trs = tf.shape[0]
    max_lag = max(FIR_LAGS)
    n_fir = n_trs - max_lag
    if n_fir < 10:
        return None
    X = np.zeros((n_fir, HIDDEN_DIM * len(FIR_LAGS)), dtype=np.float32)
    for j, lag in enumerate(FIR_LAGS):
        cs = j * HIDDEN_DIM
        X[:, cs:cs + HIDDEN_DIM] = tf[max_lag - lag:n_trs - lag]

    img = nib.load(str(bold_path))
    data = img.get_fdata()
    data_2d = data.reshape(-1, data.shape[-1])
    stds = data_2d.std(axis=1)
    bold_2d = data_2d[stds > 1e-6]
    n_avail = bold_2d.shape[0]
    if n_avail > n_voxels:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_avail, size=n_voxels, replace=False)
        bold_2d = bold_2d[idx]

    n_trs_bold = bold_2d.shape[1]
    X = X[:n_trs_bold]
    Y = bold_2d.T[:X.shape[0]]
    if X.shape[0] < 20:
        return None

    # Vectorized 5-fold CV: β = (X^TX + αI)^(-1) X^TY for all voxels
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros_like(Y)
    for tr_idx, te_idx in kf.split(X):
        Xtr, Xte = X[tr_idx], X[te_idx]
        Ytr = Y[tr_idx]
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)
        nf = Xtr_s.shape[1]
        beta = np.linalg.solve(Xtr_s.T @ Xtr_s + 100.0 * np.eye(nf),
                               Xtr_s.T @ Ytr)
        preds[te_idx] = Xte_s @ beta

    r_map = np.zeros(n_voxels, dtype=np.float32)
    for v in range(n_voxels):
        yv, pv = Y[:, v], preds[:, v]
        if yv.std() > 1e-8 and pv.std() > 1e-8:
            r, _ = pearsonr(yv, pv)
            if not np.isnan(r):
                r_map[v] = float(r)

    return {
        "mean_r": float(np.nanmean(r_map)),
        "max_r": float(np.nanmax(r_map)),
        "r_map": r_map,
    }


def main():
    global DEVICE, HIDDEN_DIM

    parser = argparse.ArgumentParser()
    parser.add_argument("--core-only", action="store_true",
                        help="Only 25 stories in all 8 subjects")
    args = parser.parse_args()

    # Find valid pairs
    tg_dir = ND / "derivatives" / "TextGrids"
    tg_stories = {p.stem for p in tg_dir.glob("*.TextGrid")}
    pairs = []
    subj_stories = {}
    for subj_dir in sorted(ND.glob("sub-UTS*")):
        subj = subj_dir.name
        stories = set()
        for bf in sorted(subj_dir.glob("ses-*/func/*_bold.nii.gz")):
            m = re.search(r'task-(.+?)_bold', bf.stem)
            if not m:
                continue
            story = m.group(1)
            if any(l in story.lower() for l in LOCALIZERS):
                continue
            if story not in tg_stories:
                continue
            stories.add(story)
            pairs.append((subj, story, bf))
        subj_stories[subj] = stories

    if args.core_only:
        # Stories present in ALL subjects
        core = set.intersection(*subj_stories.values())
        pairs = [(s, t, p) for s, t, p in pairs if t in core]
        print(f"Core-only: {len(core)} stories × {len(subj_stories)} subjects "
              f"= {len(pairs)} pairs")
        for story in sorted(core)[:5]:
            print(f"  {story}")
    else:
        print(f"All pairs: {len(pairs)}, {len(set(s for _,s,_ in pairs))} stories")

    # Load model
    print("Loading Qwen...")
    tokenizer, model = load_model()
    DEVICE = next(model.parameters()).device
    HIDDEN_DIM = model.config.hidden_size
    print(f"Model on {DEVICE}, hidden_dim={HIDDEN_DIM}")

    # Phase 1: cache features
    stories = sorted(set(s for _, s, _ in pairs))
    for story in tqdm(stories, desc="stories"):
        extract_features(tokenizer, model, story)

    # Phase 2: encode
    all_r = {}
    for subj, story, bold_path in tqdm(pairs, desc="encoding"):
        key = f"{subj}/{story}"
        out_path = RD / f"{subj}_{story}_enc.npz"
        if out_path.exists():
            data = np.load(out_path)
            all_r[key] = {"mean_r": float(data["mean_r"]),
                          "max_r": float(data["max_r"])}
            continue
        try:
            r = encode_story(bold_path, story)
            if r is None:
                continue
            r_map = r.pop("r_map")
            np.savez(out_path, r_map=r_map, mean_r=r["mean_r"],
                     max_r=r["max_r"])
            all_r[key] = {"mean_r": r["mean_r"], "max_r": r["max_r"]}
        except Exception as e:
            print(f"\nFAIL {key}: {e}")

    with open(RD / "all_results.json", "w") as f:
        json.dump(all_r, f, indent=2)
    print(f"\nSaved {len(all_r)} results")

    # Phase 3: Group-level
    subj_means = {}
    for key, r in all_r.items():
        subj = key.split("/")[0]
        subj_means.setdefault(subj, []).append(r["mean_r"])

    print(f"\n=== Group-Level ({len(subj_means)} subjects) ===")
    print(f"{'Subject':10s} {'N':>5s} {'Mean r':>10s}")
    print("-" * 28)
    for subj in sorted(subj_means):
        vals = subj_means[subj]
        print(f"{subj:10s} {len(vals):>5d} {np.mean(vals):>10.4f}")

    avgs = [np.mean(v) for v in subj_means.values()]
    if len(avgs) >= 2:
        t, p = ttest_1samp(avgs, 0.0)
        print(f"\nt({len(avgs)-1})={t:.3f}, p={p:.6f}, "
              f"mean={np.mean(avgs):.4f}±{np.std(avgs):.4f}")

    summary = {
        "n_subjects": int(len(avgs)),
        "n_stories_total": int(len(all_r)),
        "mean": float(np.mean(avgs)),
        "std": float(np.std(avgs)),
        "t_stat": float(t) if len(avgs) >= 2 else None,
        "p_value": float(p) if len(avgs) >= 2 else None,
        "per_subject_mean_r": {s: float(np.mean(v))
                               for s, v in subj_means.items()},
    }
    with open(RD / "group_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved group_summary.json")


if __name__ == "__main__":
    main()
