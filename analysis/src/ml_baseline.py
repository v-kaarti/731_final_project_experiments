"""Tier 4: XGBoost predictive ceiling on the same engineered features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import xgboost as xgb


CATEGORICAL_DUMMIES = ("is_M2", "is_M3", "is_S02", "is_S03",
                       "S02_x_M2", "S02_x_M3", "S03_x_M2", "S03_x_M3",
                       "is_session2",
                       "is_post_antic", "is_post_catch_fa", "is_post_catch_cr")
CONTINUOUS = ("isi_z", "isi_z2", "trial_pos_z", "prev_rt_z")


@dataclass
class GBMPredictor:
    feature_cols: list[str]
    target_col: str = "log_rt_ms"
    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.05
    reg_lambda: float = 1.0
    min_child_weight: float = 5.0
    random_state: int = 0

    def fit_predict(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
        Xtr = train_df[self.feature_cols].to_numpy(dtype=float)
        ytr = train_df[self.target_col].to_numpy(dtype=float)
        Xte = test_df[self.feature_cols].to_numpy(dtype=float)

        model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            tree_method="hist",
            random_state=self.random_state,
            verbosity=0,
        )
        model.fit(Xtr, ytr)
        return model.predict(Xte)

    def fit_full(self, df: pd.DataFrame) -> xgb.XGBRegressor:
        Xtr = df[self.feature_cols].to_numpy(dtype=float)
        ytr = df[self.target_col].to_numpy(dtype=float)
        model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            tree_method="hist",
            random_state=self.random_state,
            verbosity=0,
        )
        model.fit(Xtr, ytr)
        return model


def feature_importance_table(model: xgb.XGBRegressor, feature_cols: Sequence[str]) -> pd.DataFrame:
    booster = model.get_booster()
    score = booster.get_score(importance_type="gain")
    rows = []
    for i, name in enumerate(feature_cols):
        key = f"f{i}"
        rows.append({"feature": name, "gain": float(score.get(key, 0.0))})
    return pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)


def default_feature_cols(*, include_interactions: bool = True, include_lag: bool = True) -> list[str]:
    cols = list(CATEGORICAL_DUMMIES)
    cols += list(CONTINUOUS)
    if not include_interactions:
        cols = [c for c in cols if not c.startswith("S0")]
    if not include_lag:
        cols = [c for c in cols if not c.startswith(("prev_", "is_post_"))]
    return cols
