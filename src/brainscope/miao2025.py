from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from striprtf.striprtf import rtf_to_text


ROOT = "Zizhuang-Miao-Miao2025_social-tom-ade2fa2"


@dataclass(frozen=True)
class SituationKey:
    narrative: int
    situation: int

    @property
    def sample_id(self) -> str:
        return f"narrative{self.narrative}_situation{self.situation}"


def _zip_path(*parts: str) -> str:
    return "/".join((ROOT, *parts))


def _read_zip_text(zf: zipfile.ZipFile, name: str, encoding: str = "utf-8-sig") -> str:
    with zf.open(name) as handle:
        return handle.read().decode(encoding, errors="replace")


def normalize_word(word: object) -> str:
    if pd.isna(word):
        return ""
    text = str(word).strip().lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"^[^\w']+|[^\w']+$", "", text)
    return text


def text_words(text: str) -> list[str]:
    normalized_text = text.replace("’", "'").replace("‘", "'")
    return [
        normalize_word(match.group(0))
        for match in re.finditer(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", normalized_text)
        if normalize_word(match.group(0))
    ]


def text_word_spans(text: str) -> list[dict[str, int | str]]:
    normalized_text = text.replace("’", "'").replace("‘", "'")
    spans = []
    for index, match in enumerate(re.finditer(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", normalized_text)):
        word = normalize_word(match.group(0))
        if not word:
            continue
        spans.append(
            {
                "word_index": index,
                "word": word,
                "char_start": int(match.start()),
                "char_end": int(match.end()),
            }
        )
    return spans


def read_counterbalance(zip_path: str | Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        raw = _read_zip_text(zf, _zip_path("exp_fmri", "task-narratives_counterbalance_ver-01.csv"))
    df = pd.read_csv(io.StringIO(raw))
    return df.rename(
        columns={
            "Narrative": "narrative",
            "Trial Number": "trial_number",
            "Situation": "situation_name",
            "Run Number": "run_number",
            "Duration": "duration",
            "stimulus_filename": "stimulus_file",
        }
    )


def read_duration_info(zip_path: str | Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        raw = _read_zip_text(
            zf,
            _zip_path("data", "ratings_social-tom", "preprocessed_data", "durationInfo.csv"),
        )
    return pd.read_csv(io.StringIO(raw))


def read_rating_table(zip_path: str | Path, narrative: int) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        raw = _read_zip_text(
            zf,
            _zip_path("data", "all_ratings_annotations", f"narrative{narrative}.csv"),
        )
    df = pd.read_csv(io.StringIO(raw))
    df.insert(0, "narrative", narrative)
    df = df.rename(columns={"trial": "situation", "time": "time_sec"})
    return df


def read_all_ratings(zip_path: str | Path) -> pd.DataFrame:
    return pd.concat([read_rating_table(zip_path, narrative) for narrative in range(1, 9)], ignore_index=True)


def read_text_situations(zip_path: str | Path) -> dict[SituationKey, str]:
    texts: dict[SituationKey, str] = {}
    pattern = re.compile(r"stimuli/text/Narrative(\d+)Situation(\d+)\.txt$")
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            match = pattern.search(name)
            if not match:
                continue
            key = SituationKey(int(match.group(1)), int(match.group(2)))
            texts[key] = _read_zip_text(zf, name).strip()
    return texts


def _derive_situation_texts_from_ratings(zip_path: str | Path) -> dict[SituationKey, str]:
    """Derive situation text from rating word sequences for narratives without direct text files."""
    texts: dict[SituationKey, str] = {}
    rating_table = read_all_ratings(zip_path)
    for (narrative, situation), group in rating_table.groupby(["narrative", "situation"]):
        key = SituationKey(int(narrative), int(situation))
        words = unique_consecutive_words(group["word"])
        texts[key] = " ".join(words)
    return texts


def read_all_narrative_rtf(zip_path: str | Path) -> dict[int, str]:
    texts: dict[int, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for narrative in range(1, 9):
            name = _zip_path("stimuli", "all_narratives", f"Narrative{narrative}.rtf")
            rtf = _read_zip_text(zf, name, encoding="cp1252")
            texts[narrative] = rtf_to_text(rtf).replace("\x00", "").strip()
    return texts


def read_online_loop_xlsx(zip_path: str | Path, relative_name: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(_zip_path(relative_name))
    wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    rows = list(wb.active.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def unique_consecutive_words(words: pd.Series) -> list[str]:
    output: list[str] = []
    previous: str | None = None
    for word in words:
        normalized = normalize_word(word)
        if not normalized:
            continue
        if normalized != previous:
            output.append(normalized)
        previous = normalized
    return output


def observed_word_positions(words: pd.Series) -> list[int | None]:
    positions: list[int | None] = []
    previous: str | None = None
    current_index = -1
    for word in words:
        normalized = normalize_word(word)
        if not normalized:
            positions.append(None)
            continue
        if normalized != previous:
            current_index += 1
        positions.append(current_index)
        previous = normalized
    return positions


def align_observed_to_reference(reference: list[str], observed: list[str]) -> dict[int, int]:
    matcher = SequenceMatcher(a=reference, b=observed, autojunk=False)
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.b + offset] = block.a + offset
    return mapping


def monotonic_alignment_score(reference: list[str], observed: list[str]) -> dict[str, int | float]:
    """LCS-style score for whether observed rating words follow reference text order."""
    matcher = SequenceMatcher(a=reference, b=observed, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    total = len(observed)
    return {
        "observed_words": total,
        "reference_words": len(reference),
        "matched_words": matched,
        "unmatched_words": total - matched,
        "match_rate": matched / total if total else 0.0,
    }


def build_situation_manifest(zip_path: str | Path) -> pd.DataFrame:
    counterbalance = read_counterbalance(zip_path)
    durations = read_duration_info(zip_path)
    text_situations = read_text_situations(zip_path)
    derived_texts = _derive_situation_texts_from_ratings(zip_path)
    all_texts = {**derived_texts, **text_situations}  # direct text takes priority

    rows = []
    for _, row in counterbalance[counterbalance["narrative"].between(1, 8)].iterrows():
        key = SituationKey(int(row["narrative"]), int(str(row["stimulus_file"]).split("Situation")[1].split(".")[0]))
        duration = durations[
            (durations["narrative"] == key.narrative) & (durations["situation"] == key.situation)
        ]
        text = all_texts.get(key)
        rows.append(
            {
                "sample_id": key.sample_id,
                "narrative": key.narrative,
                "situation": key.situation,
                "situation_name": row.get("situation_name"),
                "run_number": row.get("run_number"),
                "is_text_in_fmri": bool(row.get("isText")),
                "stimulus_file": row.get("stimulus_file"),
                "duration_sec": float(duration["duration_stim"].iloc[0]) if len(duration) else None,
                "has_direct_text_file": text is not None,
                "text": text,
                "word_count": len(text_words(text)) if text else 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["narrative", "situation"]).reset_index(drop=True)


def _build_rating_text_for_timepoints(rating_group: pd.DataFrame) -> str:
    """Build situation text from rating word sequence."""
    words = unique_consecutive_words(rating_group["word"])
    return " ".join(words)


def inspect_alignment(zip_path: str | Path) -> pd.DataFrame:
    ratings = read_all_ratings(zip_path)
    manifest = build_situation_manifest(zip_path)
    text_lookup = {
        (int(row.narrative), int(row.situation)): row.text
        for row in manifest.itertuples()
        if isinstance(row.text, str) and row.text
    }

    rows = []
    for (narrative, situation), group in ratings.groupby(["narrative", "situation"]):
        observed = unique_consecutive_words(group["word"])
        text = text_lookup.get((int(narrative), int(situation)))
        if text:
            score = monotonic_alignment_score(text_words(text), observed)
        else:
            score = {
                "observed_words": len(observed),
                "reference_words": 0,
                "matched_words": 0,
                "unmatched_words": len(observed),
                "match_rate": 0.0,
            }
        rows.append(
            {
                "sample_id": f"narrative{int(narrative)}_situation{int(situation)}",
                "narrative": int(narrative),
                "situation": int(situation),
                "has_direct_text_file": text is not None,
                "timepoints": len(group),
                **score,
                "mean_social": pd.to_numeric(group["social_ratings"], errors="coerce").mean(),
                "mean_tom": pd.to_numeric(group["tom_ratings"], errors="coerce").mean(),
                "included_social_timepoints": int(pd.to_numeric(group["social_included"], errors="coerce").fillna(0).sum()),
                "included_tom_timepoints": int(pd.to_numeric(group["tom_included"], errors="coerce").fillna(0).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["narrative", "situation"]).reset_index(drop=True)


def build_timepoint_table(zip_path: str | Path) -> pd.DataFrame:
    ratings = read_all_ratings(zip_path)
    manifest = build_situation_manifest(zip_path)
    text_lookup = {
        (int(row.narrative), int(row.situation)): row.text
        for row in manifest.itertuples()
        if isinstance(row.text, str) and row.text
    }

    frames = []
    for (narrative, situation), group in ratings.groupby(["narrative", "situation"], sort=True):
        text = text_lookup.get((int(narrative), int(situation)))
        if not text:
            continue
        group = group.copy()
        observed = unique_consecutive_words(group["word"])
        observed_to_reference = align_observed_to_reference(text_words(text), observed)
        spans = text_word_spans(text)
        span_by_index = {int(span["word_index"]): span for span in spans}
        observed_positions = observed_word_positions(group["word"])
        reference_positions = [observed_to_reference.get(pos) if pos is not None else None for pos in observed_positions]

        group["observed_word_index"] = observed_positions
        group["text_word_index"] = reference_positions
        group["prefix_char_end"] = [
            int(span_by_index[pos]["char_end"]) if pos is not None and pos in span_by_index else None
            for pos in reference_positions
        ]
        group["sample_id"] = f"narrative{int(narrative)}_situation{int(situation)}"
        group["has_text_alignment"] = group["text_word_index"].notna()
        frames.append(group)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    front = [
        "sample_id",
        "narrative",
        "situation",
        "time_sec",
        "word",
        "observed_word_index",
        "text_word_index",
        "prefix_char_end",
        "has_text_alignment",
        "social_ratings",
        "tom_ratings",
        "social_included",
        "tom_included",
    ]
    remaining = [column for column in df.columns if column not in front]
    return df[front + remaining]


def write_inspection(zip_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = build_situation_manifest(zip_path)
    alignment = inspect_alignment(zip_path)
    ratings = read_all_ratings(zip_path)
    timepoints = build_timepoint_table(zip_path)

    paths = {
        "manifest": out / "situation_manifest.parquet",
        "alignment": out / "alignment_inspection.parquet",
        "timepoints": out / "direct_text_timepoints.parquet",
        "ratings_sample": out / "ratings_head.csv",
        "summary": out / "summary.txt",
    }
    manifest.to_parquet(paths["manifest"], index=False)
    alignment.to_parquet(paths["alignment"], index=False)
    timepoints.to_parquet(paths["timepoints"], index=False)
    ratings.head(200).to_csv(paths["ratings_sample"], index=False)

    summary = [
        "Miao2025 inspection",
        f"situations: {len(manifest)}",
        f"direct text situations: {int(manifest['has_direct_text_file'].sum())}",
        f"rating timepoints: {len(ratings)}",
        f"direct-text aligned timepoints: {len(timepoints)}",
        f"direct-text alignment coverage: {timepoints['has_text_alignment'].mean():.4f}" if len(timepoints) else "direct-text alignment coverage: n/a",
        f"alignment rows: {len(alignment)}",
        f"mean direct-text match rate: {alignment.loc[alignment['has_direct_text_file'], 'match_rate'].mean():.4f}",
    ]
    paths["summary"].write_text("\n".join(summary) + "\n", encoding="utf-8")
    return paths
