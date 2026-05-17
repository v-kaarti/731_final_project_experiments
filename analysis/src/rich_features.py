"""17-feature design-matrix builder for Tier 1 / 3 / 4 models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


SUBJECTS = ("S01", "S02", "S03")
MODALITIES = ("M1", "M2", "M3")

REF_SUBJECT = "S01"
REF_MODALITY = "M1"


@dataclass
class RichDesign:
    df: pd.DataFrame
    feature_cols: list[str]
    target_col: str
    subject_col: str = "subject_id"
    session_col: str = "session_key"
    modality_col: str = "modality"

    def X(self) -> np.ndarray:
        return self.df[self.feature_cols].to_numpy(dtype=float)

    def y(self) -> np.ndarray:
        return self.df[self.target_col].to_numpy(dtype=float)

    def groups(self, col: str) -> np.ndarray:
        return self.df[col].to_numpy()


def _assign_session_index(raw: pd.DataFrame) -> pd.Series:
    out = pd.Series(index=raw.index, dtype=int)
    for (sid, mod), grp in raw.groupby(["subject_id", "modality"], sort=False):
        sessions_sorted = (
            grp[["session_utc"]]
            .drop_duplicates()
            .sort_values("session_utc")
            .reset_index(drop=True)
        )
        session_to_idx = {s: i + 1 for i, s in enumerate(sessions_sorted["session_utc"])}
        out.loc[grp.index] = grp["session_utc"].map(session_to_idx).astype(int)
    return out


def _within_subject_zscore(series: pd.Series, subject: pd.Series) -> pd.Series:
    g = series.groupby(subject)
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    return (series - mu) / sd


def build_rich_features(
    raw: pd.DataFrame,
    *,
    use_log_rt: bool = True,
    include_lag: bool = True,
    include_interactions: bool = True,
) -> RichDesign:
    df = raw.copy()
    df["session_index"] = _assign_session_index(df)
    df["session_key"] = df["subject_id"] + "|" + df["modality"] + "|" + df["session_utc"]

    df["log_rt_ms"] = np.where(df["rt_ms"] > 0, np.log(df["rt_ms"]), np.nan)

    df["isi_z"] = _within_subject_zscore(df["isi_ms"].astype(float), df["subject_id"])
    df["isi_z2"] = df["isi_z"] ** 2

    df["trial_pos"] = df["trial_index_in_block"].astype(float)
    df["trial_pos_z"] = _within_subject_zscore(df["trial_pos"], df["subject_id"])

    df["is_session2"] = (df["session_index"] == 2).astype(float)

    df["is_M2"] = (df["modality"] == "M2").astype(float)
    df["is_M3"] = (df["modality"] == "M3").astype(float)
    df["is_S02"] = (df["subject_id"] == "S02").astype(float)
    df["is_S03"] = (df["subject_id"] == "S03").astype(float)

    if include_interactions:
        df["S02_x_M2"] = df["is_S02"] * df["is_M2"]
        df["S02_x_M3"] = df["is_S02"] * df["is_M3"]
        df["S03_x_M2"] = df["is_S03"] * df["is_M2"]
        df["S03_x_M3"] = df["is_S03"] * df["is_M3"]

    if include_lag:
        df = df.sort_values(
            ["subject_id", "session_utc", "block_index", "trial_index_in_block"]
        ).reset_index(drop=True)

        key = df.groupby(["subject_id", "session_utc", "block_index"])
        df["prev_rt_ms"] = key["rt_ms"].shift(1)
        df["prev_outcome"] = key["outcome"].shift(1)

        df["prev_rt_z"] = _within_subject_zscore(df["prev_rt_ms"].astype(float),
                                                  df["subject_id"]).fillna(0.0)
        df["is_post_antic"] = (df["prev_outcome"].astype(str) == "anticipation").astype(float)
        df["is_post_catch_fa"] = (df["prev_outcome"].astype(str) == "false_alarm").astype(float)
        df["is_post_catch_cr"] = (df["prev_outcome"].astype(str) == "correct_rejection").astype(float)

    target_col = "log_rt_ms" if use_log_rt else "rt_ms"
    df = df[(df["trial_kind"] == "go") & (df["outcome"] == "hit") & df[target_col].notna()].copy()

    base_features = ["is_M2", "is_M3", "is_S02", "is_S03",
                     "isi_z", "isi_z2", "trial_pos_z", "is_session2"]
    if include_interactions:
        base_features += ["S02_x_M2", "S02_x_M3", "S03_x_M2", "S03_x_M3"]
    if include_lag:
        base_features += ["prev_rt_z", "is_post_antic",
                          "is_post_catch_fa", "is_post_catch_cr"]

    df = df.reset_index(drop=True)
    df.insert(0, "intercept", 1.0)
    feature_cols = ["intercept"] + base_features

    return RichDesign(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
    )


def summarize_features(rd: RichDesign) -> pd.DataFrame:
    return rd.df[rd.feature_cols].describe().T[["mean", "std", "min", "max"]].round(3)
