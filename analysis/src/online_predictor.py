"""Rich-feature, log-RT online Bayesian reaction-time predictor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from bayesian import BLRPrior, OnlineConjugateBLR


CORE_FEATURES: tuple[str, ...] = (
    "intercept",
    "is_M2", "is_M3",
    "isi_z", "isi_z2",
    "trial_pos_z",
    "is_session2",
    "prev_rt_z",
    "is_post_antic", "is_post_catch_fa", "is_post_catch_cr",
)
REF_SUBJECT = "S01"


@dataclass
class RunningMoments:
    """Welford-style numerically-stable running mean and variance."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))


@dataclass
class FeatureStatsTracker:
    isi:    dict[str, RunningMoments] = field(default_factory=dict)
    pos:    dict[str, RunningMoments] = field(default_factory=dict)
    rt:     dict[str, RunningMoments] = field(default_factory=dict)
    isi_g:  RunningMoments = field(default_factory=RunningMoments)
    pos_g:  RunningMoments = field(default_factory=RunningMoments)
    rt_g:   RunningMoments = field(default_factory=RunningMoments)

    MIN_PER_SUBJECT: int = 8

    def observe(self, subject_id: str, *, isi_ms: float, trial_pos: float,
                rt_ms: float | None) -> None:
        self.isi.setdefault(subject_id, RunningMoments()).update(isi_ms)
        self.pos.setdefault(subject_id, RunningMoments()).update(trial_pos)
        self.isi_g.update(isi_ms)
        self.pos_g.update(trial_pos)
        if rt_ms is not None and rt_ms > 0:
            self.rt.setdefault(subject_id, RunningMoments()).update(rt_ms)
            self.rt_g.update(rt_ms)

    def _z(self, val: float, local: RunningMoments, glob: RunningMoments) -> float:
        if local.n >= self.MIN_PER_SUBJECT and local.std > 0:
            return float((val - local.mean) / local.std)
        if glob.n >= 2 and glob.std > 0:
            return float((val - glob.mean) / glob.std)
        return 0.0

    def z_isi(self, subject_id: str, isi_ms: float) -> float:
        return self._z(isi_ms, self.isi.get(subject_id, RunningMoments()), self.isi_g)

    def z_pos(self, subject_id: str, trial_pos: float) -> float:
        return self._z(trial_pos, self.pos.get(subject_id, RunningMoments()), self.pos_g)

    def z_rt(self, subject_id: str, rt_ms: float) -> float:
        if not (rt_ms and rt_ms > 0):
            return 0.0
        return self._z(rt_ms, self.rt.get(subject_id, RunningMoments()), self.rt_g)


@dataclass
class RichPredictorConfig:
    intercept_prior_log_mean: float = float(np.log(250.0))
    intercept_prior_log_std: float = 0.3
    modality_prior_log_std: float = 0.3
    subject_prior_log_std: float = 0.25
    covariate_prior_log_std: float = 0.1
    indicator_prior_log_std: float = 0.15
    residual_log_std: float = 0.22
    residual_dof: float = 6.0


class RichOnlinePredictor:
    """Per-trial online Bayesian RT predictor on the log-RT scale.

    Lifecycle:

        p = RichOnlinePredictor(initial_subjects=["S01", "S02", "S03"])
        p.fit_batch(historical_df)
        p.update_one({...trial...})
        p.predict_rt(subject="S04", modality="M3", ...)
        p.onboard_new_subject("S04")
    """

    def __init__(
        self,
        initial_subjects: Iterable[str] = (REF_SUBJECT,),
        config: RichPredictorConfig | None = None,
    ):
        self.config = config or RichPredictorConfig()
        self.subjects: list[str] = []
        for s in initial_subjects:
            if s not in self.subjects:
                self.subjects.append(s)
        if REF_SUBJECT not in self.subjects:
            self.subjects.insert(0, REF_SUBJECT)
        self.subjects = [REF_SUBJECT] + [s for s in self.subjects if s != REF_SUBJECT]

        self.feature_names: list[str] = list(self._initial_feature_names())
        prior = self._build_prior(self.feature_names)
        self.blr = OnlineConjugateBLR(prior, self.feature_names)

        self.stats = FeatureStatsTracker()
        self.n_seen: int = 0

    def _initial_feature_names(self) -> list[str]:
        names: list[str] = list(CORE_FEATURES)
        for s in self.subjects:
            if s != REF_SUBJECT:
                names.append(f"is_subj_{s}")
        return names

    def _build_prior(self, feature_names: list[str]) -> BLRPrior:
        cfg = self.config
        a0 = cfg.residual_dof / 2.0
        b0 = (cfg.residual_log_std ** 2) * (a0 - 1.0)
        expected_sigma2 = b0 / (a0 - 1.0)

        p = len(feature_names)
        diag = np.zeros(p)
        mu = np.zeros(p)
        for j, name in enumerate(feature_names):
            if name == "intercept":
                marg_std = cfg.intercept_prior_log_std
                mu[j] = cfg.intercept_prior_log_mean
            elif name in ("is_M2", "is_M3"):
                marg_std = cfg.modality_prior_log_std
            elif name.startswith("is_subj_"):
                marg_std = cfg.subject_prior_log_std
            elif name in ("isi_z", "isi_z2", "trial_pos_z", "prev_rt_z"):
                marg_std = cfg.covariate_prior_log_std
            else:
                marg_std = cfg.indicator_prior_log_std
            diag[j] = expected_sigma2 / (marg_std ** 2)
        return BLRPrior(mu=mu, lambda_mat=np.diag(diag), a=a0, b=b0)

    def onboard_new_subject(self, subject_id: str) -> bool:
        if subject_id in self.subjects:
            return False
        self.subjects.append(subject_id)
        marg_std = self.config.subject_prior_log_std
        self.blr.extend_features(
            new_feature_name=f"is_subj_{subject_id}",
            prior_mean=0.0,
            prior_marginal_std_ms=marg_std,
        )
        self.feature_names = list(self.blr.feature_names)
        return True

    def feature_vector(
        self,
        *,
        subject_id: str,
        modality: str,
        isi_ms: float | None = None,
        trial_pos: float | None = None,
        prev_rt_ms: float | None = None,
        prev_outcome: str | None = None,
        is_session2: bool = False,
    ) -> np.ndarray:
        if subject_id not in self.subjects:
            raise ValueError(
                f"Unknown subject {subject_id!r}. Call onboard_new_subject() first."
            )
        x = np.zeros(len(self.feature_names))
        idx = {n: i for i, n in enumerate(self.feature_names)}
        x[idx["intercept"]] = 1.0
        if modality == "M2":
            x[idx["is_M2"]] = 1.0
        elif modality == "M3":
            x[idx["is_M3"]] = 1.0
        elif modality != "M1":
            raise ValueError(f"Unknown modality {modality!r}")

        if subject_id != REF_SUBJECT:
            col = f"is_subj_{subject_id}"
            x[idx[col]] = 1.0

        if isi_ms is not None:
            z = self.stats.z_isi(subject_id, float(isi_ms))
            x[idx["isi_z"]] = z
            x[idx["isi_z2"]] = z * z
        if trial_pos is not None:
            x[idx["trial_pos_z"]] = self.stats.z_pos(subject_id, float(trial_pos))
        if is_session2:
            x[idx["is_session2"]] = 1.0
        if prev_rt_ms is not None and prev_rt_ms > 0:
            x[idx["prev_rt_z"]] = self.stats.z_rt(subject_id, float(prev_rt_ms))
        if prev_outcome == "anticipation":
            x[idx["is_post_antic"]] = 1.0
        elif prev_outcome == "false_alarm":
            x[idx["is_post_catch_fa"]] = 1.0
        elif prev_outcome == "correct_rejection":
            x[idx["is_post_catch_cr"]] = 1.0
        return x

    def update_one(self, trial: dict) -> None:
        sid = trial["subject_id"]
        if sid not in self.subjects:
            self.onboard_new_subject(sid)
        rt_ms = float(trial["rt_ms"])
        if not (rt_ms > 0):
            return
        x = self.feature_vector(
            subject_id=sid,
            modality=trial["modality"],
            isi_ms=trial.get("isi_ms"),
            trial_pos=trial.get("trial_pos", trial.get("trial_index_in_block")),
            prev_rt_ms=trial.get("prev_rt_ms"),
            prev_outcome=trial.get("prev_outcome"),
            is_session2=bool(trial.get("is_session2", False)),
        )
        y_log = float(np.log(rt_ms))
        self.blr.update(x.reshape(1, -1), np.array([y_log]))
        self.stats.observe(
            sid,
            isi_ms=float(trial.get("isi_ms") or 0.0),
            trial_pos=float(trial.get("trial_pos", trial.get("trial_index_in_block", 0.0)) or 0.0),
            rt_ms=rt_ms,
        )
        self.n_seen += 1

    def fit_batch(self, df: pd.DataFrame) -> "RichOnlinePredictor":
        d = df.copy()
        if "outcome" in d.columns:
            d = d[d["outcome"] == "hit"]
        d = d.sort_values(
            [c for c in ("subject_id", "session_utc", "block_index", "trial_index_in_block")
             if c in d.columns]
        ).reset_index(drop=True)

        d["prev_rt_ms"] = d.groupby(
            [c for c in ("subject_id", "session_utc", "block_index") if c in d.columns]
        )["rt_ms"].shift(1) if "session_utc" in d.columns else np.nan
        if "outcome" in df.columns:
            d["prev_outcome"] = d.groupby(
                [c for c in ("subject_id", "session_utc", "block_index") if c in d.columns]
            )["outcome"].shift(1)
        else:
            d["prev_outcome"] = None

        if "session_utc" in d.columns:
            session_indices = {}
            for (sid, mod), grp in d.groupby(["subject_id", "modality"]):
                sessions = sorted(grp["session_utc"].unique())
                session_indices.update(
                    {(sid, mod, s): i + 1 for i, s in enumerate(sessions)}
                )
            d["session_index"] = d.apply(
                lambda r: session_indices.get((r["subject_id"], r["modality"], r["session_utc"]), 1),
                axis=1,
            )
            d["is_session2"] = (d["session_index"] == 2).astype(int)
        else:
            d["is_session2"] = 0

        for _, row in d.iterrows():
            self.update_one({
                "subject_id": row["subject_id"],
                "modality": row["modality"],
                "rt_ms": row["rt_ms"],
                "isi_ms": row.get("isi_ms"),
                "trial_pos": row.get("trial_index_in_block"),
                "prev_rt_ms": row.get("prev_rt_ms"),
                "prev_outcome": row.get("prev_outcome"),
                "is_session2": bool(row.get("is_session2", 0)),
            })
        return self

    def predict_rt(
        self,
        *,
        subject_id: str,
        modality: str,
        isi_ms: float | None = None,
        trial_pos: float | None = None,
        prev_rt_ms: float | None = None,
        prev_outcome: str | None = None,
        is_session2: bool = False,
        alpha: float = 0.05,
    ) -> dict:
        if subject_id not in self.subjects:
            self.onboard_new_subject(subject_id)
        x = self.feature_vector(
            subject_id=subject_id,
            modality=modality,
            isi_ms=isi_ms,
            trial_pos=trial_pos,
            prev_rt_ms=prev_rt_ms,
            prev_outcome=prev_outcome,
            is_session2=is_session2,
        )
        log_pred = self.blr.predict(x.reshape(1, -1), alpha=alpha).iloc[0]
        mean_log = float(log_pred["mean"])
        std_log = float(log_pred["std"])
        return {
            "subject_id": subject_id,
            "modality": modality,
            "mean_ms":   float(np.exp(mean_log + 0.5 * std_log ** 2)),
            "median_ms": float(np.exp(mean_log)),
            "ci_lo_ms":  float(np.exp(log_pred["ci_lo"])),
            "ci_hi_ms":  float(np.exp(log_pred["ci_hi"])),
            "mean_log":  mean_log,
            "std_log":   std_log,
            "n_seen":    self.n_seen,
        }

    def predict_grid(self, subjects: list[str] | None = None) -> pd.DataFrame:
        if subjects is None:
            subjects = list(self.subjects)
        rows = []
        for sid in subjects:
            for m in ("M1", "M2", "M3"):
                p = self.predict_rt(subject_id=sid, modality=m)
                rows.append({
                    "subject_id": sid, "modality": m,
                    "median_ms": p["median_ms"], "mean_ms": p["mean_ms"],
                    "ci_lo_ms": p["ci_lo_ms"], "ci_hi_ms": p["ci_hi_ms"],
                })
        return pd.DataFrame(rows)

    def coefficient_table(self) -> pd.DataFrame:
        return self.blr.coef_posterior()

    def n_features(self) -> int:
        return len(self.feature_names)

    def clone(self) -> "RichOnlinePredictor":
        import copy
        return copy.deepcopy(self)
