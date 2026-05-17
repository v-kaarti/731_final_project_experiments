"""Holdout protocols: within-session, across-session, LOSO with onboarding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd


@dataclass
class Split:
    train_idx: np.ndarray
    test_idx: np.ndarray
    meta: dict


def within_session_split(
    df: pd.DataFrame,
    test_frac: float = 0.2,
    sort_cols: tuple[str, ...] = ("trial_index_in_block",),
) -> Iterator[Split]:
    key_cols = ["subject_id", "modality", "session_utc"]
    for key, grp in df.groupby(key_cols, sort=False):
        sub_idx = grp.sort_values(["block_index", *sort_cols]).index.to_numpy()
        n = len(sub_idx)
        n_test = max(1, int(round(n * test_frac)))
        train = sub_idx[:-n_test]
        test = sub_idx[-n_test:]
        sid, mod, sess = key
        yield Split(
            train_idx=train,
            test_idx=test,
            meta={"subject": sid, "modality": mod, "session": sess,
                  "n_train": len(train), "n_test": len(test)},
        )


def across_session_split(df: pd.DataFrame) -> Iterator[Split]:
    for (sid, mod), grp in df.groupby(["subject_id", "modality"], sort=False):
        sessions = sorted(grp["session_index"].dropna().unique())
        if len(sessions) < 2:
            continue
        s1 = grp[grp["session_index"] == sessions[0]].index.to_numpy()
        s2 = grp[grp["session_index"] == sessions[1]].index.to_numpy()

        background = df.index.difference(s2)
        train = np.array(sorted(set(background.tolist())))
        test = s2
        yield Split(
            train_idx=train,
            test_idx=test,
            meta={
                "subject": sid, "modality": mod,
                "train_session": sessions[0], "test_session": sessions[1],
                "n_train": len(train), "n_test": len(test),
            },
        )


def loso_onboarding_split(
    df: pd.DataFrame,
    ks: tuple[int, ...] = (0, 5, 10, 20, 50, 100),
) -> Iterator[Split]:
    subjects = sorted(df["subject_id"].unique())
    for held in subjects:
        held_idx = (
            df[df["subject_id"] == held]
            .sort_values(["session_utc", "block_index", "trial_index_in_block"])
            .index.to_numpy()
        )
        other_idx = df[df["subject_id"] != held].index.to_numpy()
        for k in ks:
            k_eff = min(k, len(held_idx) - 1)
            onboard_idx = held_idx[:k_eff]
            test_idx = held_idx[k_eff:]
            train_idx = np.array(sorted(set(other_idx.tolist()) | set(onboard_idx.tolist())))
            yield Split(
                train_idx=train_idx,
                test_idx=test_idx,
                meta={
                    "held_out_subject": held, "k_onboard": k_eff,
                    "n_train": len(train_idx), "n_test": len(test_idx),
                },
            )


def _safe_exp_inv(pred_log: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(pred_log, 1.0, 12.0))


def score_split(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    target_col: str = "log_rt_ms",
    true_rt_col: str = "rt_ms",
) -> dict:
    train_df = df.loc[train_idx]
    test_df = df.loc[test_idx]
    if len(train_df) == 0 or len(test_df) == 0:
        return {"n_train": len(train_df), "n_test": len(test_df),
                "rmse_ms": float("nan"), "mae_ms": float("nan")}

    yhat = fit_predict(train_df, test_df)
    if target_col == "log_rt_ms":
        yhat_ms = _safe_exp_inv(np.asarray(yhat, dtype=float))
    else:
        yhat_ms = np.asarray(yhat, dtype=float)
    y_true_ms = test_df[true_rt_col].to_numpy(dtype=float)

    err = yhat_ms - y_true_ms
    return {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "rmse_ms": float(np.sqrt(np.mean(err ** 2))),
        "mae_ms": float(np.mean(np.abs(err))),
        "bias_ms": float(np.mean(err)),
    }


def aggregate_scores(scored: list[dict]) -> dict:
    df = pd.DataFrame(scored)
    if df.empty or df["n_test"].sum() == 0:
        return {"rmse_ms": float("nan"), "mae_ms": float("nan"), "n_test_total": 0}
    w = df["n_test"].to_numpy(dtype=float)
    return {
        "rmse_ms": float(np.average(df["rmse_ms"], weights=w)),
        "mae_ms":  float(np.average(df["mae_ms"], weights=w)),
        "bias_ms": float(np.average(df["bias_ms"], weights=w)),
        "n_test_total": int(w.sum()),
        "n_splits": int(len(df)),
    }
