"""Load and clean per-trial reaction-time CSVs."""

from __future__ import annotations

import glob
import os
import warnings
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

DEFAULT_RT_LOWER_MS = 100.0
DEFAULT_RT_UPPER_MS = 1500.0
MIN_VALID_TRIALS_PER_BLOCK = 90

EXPECTED_COLUMNS: tuple[str, ...] = (
    "subject_id", "session_utc", "block_index", "modality",
    "trial_index_in_block", "trial_kind", "isi_ms", "rt_ms", "outcome",
)


@dataclass
class LoadResult:
    raw: pd.DataFrame
    go_clean: pd.DataFrame
    summary: pd.DataFrame


def load_all(raw_dir: str = "data/raw",
             rt_lower_ms: float = DEFAULT_RT_LOWER_MS,
             rt_upper_ms: float = DEFAULT_RT_UPPER_MS) -> LoadResult:
    paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    if not paths:
        raise FileNotFoundError(
            f"No CSVs found under {raw_dir!r}. "
            "Place per-block CSVs there before running the pipeline."
        )

    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p)
        except Exception as e:
            warnings.warn(f"Failed to read {p}: {e}")
            continue
        df["source_file"] = os.path.basename(p)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = _coerce_types(raw)

    go = raw[raw["trial_kind"] == "go"].copy()
    go_valid = go[go["outcome"] == "hit"].copy()
    go_valid = go_valid[(go_valid["rt_ms"] >= rt_lower_ms) & (go_valid["rt_ms"] <= rt_upper_ms)].copy()

    summary = (
        go.groupby(["subject_id", "modality"])
        .agg(
            n_go=("outcome", "size"),
            n_hits=("outcome", lambda s: (s == "hit").sum()),
            n_miss=("outcome", lambda s: (s == "miss").sum()),
            n_antic=("outcome", lambda s: (s == "anticipation").sum()),
            median_rt_ms=("rt_ms", lambda s: s[s > 0].median()),
        )
        .reset_index()
    )

    for _, row in summary.iterrows():
        if row["n_hits"] < MIN_VALID_TRIALS_PER_BLOCK:
            warnings.warn(
                f"Block under-sampled: subject={row['subject_id']} "
                f"modality={row['modality']} n_hits={row['n_hits']}"
            )

    return LoadResult(raw=raw, go_clean=go_valid, summary=summary)


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "block_index", "trial_index_in_block", "isi_ms",
        "t_block_start_unix_ms", "t_stim_scheduled_ms", "t_stim_rendered_ms",
        "t_response_ms", "rt_ms", "unity_frame_index", "unity_display_hz",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["subject_id"] = df["subject_id"].astype(str).str.upper()
    df["modality"] = df["modality"].astype(str).str.upper()
    df["outcome"] = df["outcome"].astype(str).str.lower()
    df["trial_kind"] = df["trial_kind"].astype(str).str.lower()
    outcome_aliases = {
        "correctrejection": "correct_rejection",
        "falsealarm": "false_alarm",
    }
    df["outcome"] = df["outcome"].replace(outcome_aliases)
    return df


def make_design_matrix(go_clean: pd.DataFrame, reference: str = "M1") -> pd.DataFrame:
    out = go_clean.copy()
    others = [m for m in ("M1", "M2", "M3") if m != reference]
    for m in others:
        out[f"is_{m}"] = (out["modality"] == m).astype(int)
    return out


def iter_subjects(df: pd.DataFrame) -> Iterable[tuple[str, pd.DataFrame]]:
    for sid, sub in df.groupby("subject_id"):
        yield sid, sub
