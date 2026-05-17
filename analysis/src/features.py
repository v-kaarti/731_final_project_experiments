"""Shared design-matrix builder used by both OLS and Bayesian models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

CORE_FEATURES = ("intercept", "is_M2", "is_M3")
ALL_MODALITIES = ("M1", "M2", "M3")


@dataclass
class DesignSpec:
    reference_subject: str
    known_subjects: list[str] = field(default_factory=list)

    @property
    def feature_names(self) -> list[str]:
        subject_dummies = [f"is_subj_{s}" for s in self.known_subjects if s != self.reference_subject]
        return list(CORE_FEATURES) + subject_dummies

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def n_subject_dummies(self) -> int:
        return len([s for s in self.known_subjects if s != self.reference_subject])

    def add_subject(self, subject_id: str) -> bool:
        if subject_id in self.known_subjects:
            return False
        self.known_subjects.append(subject_id)
        return subject_id != self.reference_subject

    def encode(self, modality: str, subject_id: str) -> np.ndarray:
        if subject_id not in self.known_subjects:
            raise ValueError(
                f"Subject {subject_id!r} is not registered yet. Call add_subject() first."
            )
        if modality not in ALL_MODALITIES:
            raise ValueError(f"Unknown modality {modality!r}.")
        row = np.zeros(self.n_features)
        row[0] = 1.0
        if modality == "M2":
            row[1] = 1.0
        elif modality == "M3":
            row[2] = 1.0
        if subject_id != self.reference_subject:
            idx = 3 + [s for s in self.known_subjects if s != self.reference_subject].index(subject_id)
            row[idx] = 1.0
        return row

    def encode_batch(self, modalities: Iterable[str], subject_ids: Iterable[str]) -> np.ndarray:
        modalities = list(modalities)
        subject_ids = list(subject_ids)
        if len(modalities) != len(subject_ids):
            raise ValueError("modalities and subject_ids must be the same length")
        return np.vstack([self.encode(m, s) for m, s in zip(modalities, subject_ids)])


def build_design_from_dataframe(
    df: pd.DataFrame,
    reference_subject: str | None = None,
) -> tuple[np.ndarray, np.ndarray, DesignSpec, pd.DataFrame]:
    if reference_subject is None:
        reference_subject = df["subject_id"].iloc[0]

    spec = DesignSpec(reference_subject=reference_subject)
    for s in df["subject_id"].unique():
        spec.add_subject(s)

    X = spec.encode_batch(df["modality"].tolist(), df["subject_id"].tolist())
    y = df["rt_ms"].to_numpy(dtype=float)
    return X, y, spec, df.reset_index(drop=True)
