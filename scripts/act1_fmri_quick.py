#!/usr/bin/env python3
"""Quick group-level fMRI encoding on 5 UTS01 stories. Saves per-story."""
import sys, os, re, json, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import nibabel as nib
import torch
from scipy.stats import ttest_1samp
from brainscope.act1.encoding import voxel_encoding
from brainscope.act1.features import load_model
from brainscope.act1.config import DATA_DIR

ND = DATA_DIR / "narratives"
RD = DATA_DIR / "act1" / "encoding_results"
RD.mkdir(parents=True, exist_ok=True)
SUBJ = "UTS01"; TR = 2.0; N_VOX = 2000

# Stories to process
STORIES = [
    "adventuresinsayingyes", "avatar", "becomingindian",
    "bluehope", "buck",
]

def parse_textgrid(path):
    with open(path) as f:
        t = f.read()
    m = re.search(r'name\s*=\s*"word"', t)
    if not m: return [], []
    s = m.end()
    im = re.search(r'intervals:\s*size\s*=\s*(\d+)', t[s:])
    if not im: return [], []
    bs = s + im.end()
    pat = (r'intervals\s*\[\d+\]:\s*\n\s*xmin\s*=\s*([\d.]+)\s*\n'
           r'\s*xmax\s*=\s*([\d.]+)\s*\n\s*text\s*=\s*"([^"]*)"')
    words, onsets = [], []
    for m in re.finditer(pat, t[bs:]):
        w = m.group(3).strip()
        if w and w != "sp":
            words.append(w); onsets.append(float(m.group(1)))
    return words, onsets


def words_to_tr(words, onsets, pwf):
    ntr = int(np.ceil(onsets[-1]/TR)) if onsets else 0
    if ntr == 0: return np.zeros((0,pwf.shape[1]),dtype=np.float32)
    tf = np.zeros((ntr,pwf.shape[1]),dtype=np.float32)
    tc = np.zeros(ntr,dtype=np.int32)
    for i,o in enumerate(onsets):
        ti = int(o/TR)
        if ti < ntr: tf[ti] += pwf[i]; tc[ti] += 1
    for t in range(ntr):
        if tc[t] > 0: tf[t] /= tc[t]
    return tf


def extract_features(words, model, tokenizer):
    dev = next(model.parameters()).device
    hdim = model.config.get_text_config().hidden_size
    nw = len(words)
    segs, rngs = [], []
    for start in range(0, nw, 32):
        end = min(start+64, nw)
        segs.append(" ".join(words[start:end]))
        rngs.append((start,end))
        if end >= nw: break

    wf = np.zeros((nw,hdim), dtype=np.float32)
    wc = np.zeros(nw, dtype=np.int32)

    for bs in range(0, len(segs), 4):
        be = min(bs+4, len(segs))
        enc = tokenizer(segs[bs:be], return_tensors="pt", truncation=True,
                        max_length=84, padding=True)
        enc = {k:v.to(dev) for k,v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        for j in range(be-bs):
            sw,ew = rngs[bs+j]
            al = (enc["attention_mask"][j]==1).sum().item()
            half = max(1, al//2)
            sv = torch.stack(
                [h[j,al-half:al].float().mean(dim=0) for h in hs[1:]], dim=0
            ).mean(dim=0).cpu().numpy()
            for wi in range(sw,ew): wf[wi] += sv; wc[wi] += 1
    for i in range(nw):
        if wc[i] > 0: wf[i] /= wc[i]
    return wf


def load_bold(subj, story):
    for sd in sorted((ND/f"sub-{subj}").glob("ses-*")):
        ms = list(sd.glob(f"func/*task-{story}*_bold.nii.gz"))
        if ms:
            img = nib.load(str(ms[0]))
            d = img.get_fdata()
            m3 = (d[:,:,0,0] != 0)
            nv = int(m3.sum()); nt = d.shape[3]
            b = np.zeros((nt,nv), dtype=np.float32)
            for t in range(nt): b[t] = d[:,:,0,t][m3]
            return b, m3
    return None, None


print("Loading model...")
tokenizer, model = load_model()
print(f"Model on {next(model.parameters()).device}")

story_mean_r = []; story_max_r = []; story_pos05 = []; story_names = []

for story in STORIES:
    print(f"\n--- {story} ---")
    tgp = ND/"derivatives"/"TextGrids"/f"{story}.TextGrid"
    if not tgp.exists(): print("  No TextGrid"); continue

    words, onsets = parse_textgrid(tgp)
    bold, _ = load_bold(SUBJ, story)
    if bold is None: print("  No BOLD"); continue

    print(f"  {len(words)} words, {bold.shape[1]} voxels, {bold.shape[0]} TRs")

    t0 = time.time()
    wf = extract_features(words, model, tokenizer)
    tf = words_to_tr(words, onsets, wf)
    nt = min(tf.shape[0], bold.shape[0])
    tf, bold = tf[:nt], bold[:nt]

    nv = min(N_VOX, bold.shape[1])
    idx = np.linspace(0, bold.shape[1]-1, nv, dtype=int)
    bold_s = bold[:, idx]

    result = voxel_encoding(tf, bold_s, delay_trs=[1,2,3,4], alpha=100.0, cv=5, progress=True)
    elapsed = time.time() - t0

    rm = result.r_map
    valid = rm[~np.isnan(rm)]
    mr = valid.mean(); xr = valid.max(); p05 = (valid > 0.05).mean()
    print(f"  Done in {elapsed:.0f}s | mean r={mr:.4f} max r={xr:.4f} >0.05={p05:.1%}")

    story_mean_r.append(mr); story_max_r.append(xr)
    story_pos05.append(p05); story_names.append(story)

    # Save per-story
    np.savez_compressed(RD/f"{SUBJ}_{story}_enc.npz",
                        r_map=rm, mean_r=mr, max_r=xr, pos05=p05)
    del bold, bold_s, wf, tf, result

# ── Group-level ──
n = len(story_names)
print(f"\n{'='*60}")
print(f"GROUP-LEVEL: {n} stories")
print(f"{'='*60}")
for i, name in enumerate(story_names):
    print(f"  {name:35s}  mean_r={story_mean_r[i]:+.4f}  max_r={story_max_r[i]:+.4f}  >0.05={story_pos05[i]:.3f}")

srm = np.array(story_mean_r); sxr = np.array(story_max_r); sp = np.array(story_pos05)
t1, p1 = ttest_1samp(srm, 0.0)
t2, p2 = ttest_1samp(sxr, 0.0)
print(f"\nMean r: {srm.mean():.4f} ± {srm.std():.4f}, t({n-1})={t1:.3f}, p={p1:.4f}")
print(f"Max r:  {sxr.mean():.4f} ± {sxr.std():.4f}, t({n-1})={t2:.3f}, p={p2:.4f}")
print(f">0.05 frac: {sp.mean():.3f} ± {sp.std():.3f}")

results = {
    "subject": SUBJ, "n_stories": n, "story_names": story_names,
    "per_story_mean_r": [float(x) for x in srm],
    "per_story_max_r": [float(x) for x in sxr],
    "per_story_pos05": [float(x) for x in sp],
    "group_mean_r": float(srm.mean()), "group_mean_r_std": float(srm.std()),
    "group_max_r": float(sxr.mean()), "group_max_r_std": float(sxr.std()),
    "ttest_mean_r_t": float(t1), "ttest_mean_r_p": float(p1),
    "ttest_max_r_t": float(t2), "ttest_max_r_p": float(p2),
}
with open(RD / "group_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {RD / 'group_results.json'}")
