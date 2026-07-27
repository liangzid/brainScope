#!/usr/bin/env python3
"""Download all Narratives fMRI subjects from OpenNeuro ds003020 via openneuro-py.

Usage:
    uv run python scripts/act1_fmri_download.py              # all UTS01-UTS08
    uv run python scripts/act1_fmri_download.py --dry-run     # check existing
    uv run python scripts/act1_fmri_download.py --subjects UTS02  # specific
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from brainscope.act1.config import DATA_DIR

NARRATIVES_DIR = DATA_DIR / "narratives"
ALL_SUBJECTS = [f"UTS0{i}" for i in range(1, 9)]


def check_existing():
    """Report what's already on disk."""
    print("Existing data inventory:")
    for subj in ALL_SUBJECTS:
        subj_dir = NARRATIVES_DIR / f"sub-{subj}"
        if subj_dir.exists():
            bold = len(list(subj_dir.glob("ses-*/func/*_bold.nii.gz")))
            anat = len(list(subj_dir.glob("ses-*/anat/*_T1w.nii.gz")))
            print(f"  {subj}: {bold} BOLD, {anat} T1w  [EXISTS]")
        else:
            print(f"  {subj}: [MISSING]")
    tg_dir = NARRATIVES_DIR / "derivatives" / "TextGrids"
    if tg_dir.exists():
        print(f"  TextGrids: {len(list(tg_dir.glob('*.TextGrid')))} files [EXISTS]")
    else:
        print("  TextGrids: [MISSING]")
    total = sum(f.stat().st_size for f in NARRATIVES_DIR.rglob("*") if f.is_file())
    print(f"  Total on disk: {total / 1e9:.1f} GB")


def download_subjects(subjects):
    """Download one subject at a time via openneuro-py."""
    from openneuro import download

    for subj in subjects:
        subj_dir = NARRATIVES_DIR / f"sub-{subj}"
        if subj_dir.exists():
            bold = len(list(subj_dir.glob("ses-*/func/*_bold.nii.gz")))
            if bold > 0:
                print(f"{subj}: already has {bold} BOLD files — skip")
                continue

        print(f"Downloading {subj}...")
        try:
            download(
                dataset="ds003020",
                target_dir=str(NARRATIVES_DIR),
                include=f"sub-{subj}",
            )
            bold = len(list(subj_dir.glob("ses-*/func/*_bold.nii.gz")))
            print(f"  {subj} done: {bold} BOLD files")
        except Exception as e:
            print(f"  {subj} FAILED: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        check_existing()
        return

    subjects = args.subjects if args.subjects else ALL_SUBJECTS
    print(f"Target: {subjects}")
    check_existing()
    download_subjects(subjects)
    print("\nFinal:")
    check_existing()


if __name__ == "__main__":
    main()
