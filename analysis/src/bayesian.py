"""Online Bayesian Linear Regression with conjugate Normal-Inverse-Gamma prior."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from features import DesignSpec


@dataclass
class BLRPrior:
    mu: np.ndarray
    lambda_mat: np.ndarray
    a: float
    b: float

    def copy(self) -> "BLRPrior":
        return BLRPrior(
            mu=self.mu.copy(),
            lambda_mat=self.lambda_mat.copy(),
            a=float(self.a),
            b=float(self.b),
        )


def make_hierarchical_style_prior(
    spec: DesignSpec,
    intercept_mean_ms: float = 280.0,
    intercept_marginal_std_ms: float = 80.0,
    modality_marginal_std_ms: float = 50.0,
    subject_marginal_std_ms: float = 40.0,
    residual_std_ms: float = 50.0,
    residual_dof: float = 6.0,
) -> BLRPrior:
    a0 = residual_dof / 2.0
    b0 = (residual_std_ms ** 2) * (a0 - 1.0)
    expected_sigma2 = b0 / (a0 - 1.0)

    p = spec.n_features
    diag = np.zeros(p)
    diag[0] = expected_sigma2 / (intercept_marginal_std_ms ** 2)
    diag[1] = expected_sigma2 / (modality_marginal_std_ms ** 2)
    diag[2] = expected_sigma2 / (modality_marginal_std_ms ** 2)
    for i in range(3, p):
        diag[i] = expected_sigma2 / (subject_marginal_std_ms ** 2)

    lambda_0 = np.diag(diag)
    mu_0 = np.zeros(p)
    mu_0[0] = intercept_mean_ms
    return BLRPrior(mu=mu_0, lambda_mat=lambda_0, a=a0, b=b0)


class OnlineConjugateBLR:
    def __init__(self, prior: BLRPrior, feature_names: list[str]):
        if len(feature_names) != prior.mu.shape[0]:
            raise ValueError("feature_names length must match prior.mu length")
        self.prior = prior.copy()
        self.feature_names = list(feature_names)

        self.mu = prior.mu.copy()
        self.lam = prior.lambda_mat.copy()
        self.a = float(prior.a)
        self.b = float(prior.b)

        self.n_seen = 0
        self.history: list[dict] = []
        self._snapshot()

    def update(self, X: np.ndarray, y: np.ndarray) -> "OnlineConjugateBLR":
        X = np.atleast_2d(X).astype(float)
        y = np.atleast_1d(y).astype(float)
        if X.shape[1] != self.mu.shape[0]:
            raise ValueError(
                f"X has {X.shape[1]} columns but model expects {self.mu.shape[0]}. "
                f"Did you forget to call extend_features() for a new subject?"
            )

        lam_new = self.lam + X.T @ X
        rhs = self.lam @ self.mu + X.T @ y
        mu_new = np.linalg.solve(lam_new, rhs)
        n = X.shape[0]
        a_new = self.a + n / 2.0
        quad_old = self.mu @ self.lam @ self.mu
        quad_new = mu_new @ lam_new @ mu_new
        b_new = self.b + 0.5 * (y @ y + quad_old - quad_new)
        b_new = max(b_new, 1e-9)

        self.mu = mu_new
        self.lam = lam_new
        self.a = a_new
        self.b = b_new
        self.n_seen += n
        self._snapshot()
        return self

    def extend_features(self, new_feature_name: str, prior_mean: float = 0.0,
                        prior_marginal_std_ms: float = 40.0) -> None:
        expected_sigma2 = self.b / (self.a - 1.0) if self.a > 1.0 else (prior_marginal_std_ms ** 2)
        new_lam_jj = expected_sigma2 / (prior_marginal_std_ms ** 2)

        p_old = self.mu.shape[0]
        mu_new = np.zeros(p_old + 1)
        mu_new[:p_old] = self.mu
        mu_new[p_old] = prior_mean

        lam_new = np.zeros((p_old + 1, p_old + 1))
        lam_new[:p_old, :p_old] = self.lam
        lam_new[p_old, p_old] = new_lam_jj

        self.mu = mu_new
        self.lam = lam_new
        self.feature_names.append(new_feature_name)
        self._snapshot()

    def coef_posterior(self) -> pd.DataFrame:
        cov_scale = self.b / self.a
        try:
            lam_inv = np.linalg.inv(self.lam)
        except np.linalg.LinAlgError:
            lam_inv = np.linalg.pinv(self.lam)
        cov = cov_scale * lam_inv
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
        df = 2.0 * self.a
        t_mult = stats.t.ppf(0.975, df)
        return pd.DataFrame({
            "feature": self.feature_names,
            "mean": self.mu,
            "std": std,
            "ci_lo": self.mu - t_mult * std,
            "ci_hi": self.mu + t_mult * std,
        })

    def sigma2_posterior(self) -> dict:
        mean = self.b / (self.a - 1.0) if self.a > 1.0 else float("nan")
        ci_lo = float(stats.invgamma.ppf(0.025, a=self.a, scale=self.b))
        ci_hi = float(stats.invgamma.ppf(0.975, a=self.a, scale=self.b))
        median = float(stats.invgamma.ppf(0.5, a=self.a, scale=self.b))
        return {"mean": mean, "median": median, "ci_lo": ci_lo, "ci_hi": ci_hi,
                "a": self.a, "b": self.b}

    def predict(self, X: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
        X = np.atleast_2d(X).astype(float)
        if X.shape[1] != self.mu.shape[0]:
            raise ValueError(
                f"X has {X.shape[1]} columns but model expects {self.mu.shape[0]}."
            )
        cov_scale = self.b / self.a
        try:
            lam_inv = np.linalg.inv(self.lam)
        except np.linalg.LinAlgError:
            lam_inv = np.linalg.pinv(self.lam)
        mean = X @ self.mu
        var = cov_scale * (1.0 + np.einsum("ij,jk,ik->i", X, lam_inv, X))
        std = np.sqrt(np.clip(var, 0, None))
        df = 2.0 * self.a
        t_mult = stats.t.ppf(1.0 - alpha / 2.0, df)
        return pd.DataFrame({
            "mean": mean,
            "std": std,
            "ci_lo": mean - t_mult * std,
            "ci_hi": mean + t_mult * std,
        })

    def predict_one(self, spec: DesignSpec, modality: str, subject_id: str,
                    alpha: float = 0.05) -> dict:
        x = spec.encode(modality, subject_id).reshape(1, -1)
        row = self.predict(x, alpha=alpha).iloc[0]
        return {
            "modality": modality, "subject_id": subject_id,
            "mean": float(row["mean"]), "std": float(row["std"]),
            "ci_lo": float(row["ci_lo"]), "ci_hi": float(row["ci_hi"]),
        }

    def log_marginal_likelihood(self, X: np.ndarray, y: np.ndarray) -> float:
        X = np.atleast_2d(X).astype(float)
        y = np.atleast_1d(y).astype(float)
        n = X.shape[0]
        try:
            lam_inv = np.linalg.inv(self.lam)
        except np.linalg.LinAlgError:
            lam_inv = np.linalg.pinv(self.lam)
        mean = X @ self.mu
        cov = (self.b / self.a) * (np.eye(n) + X @ lam_inv @ X.T)
        df = 2.0 * self.a
        try:
            return float(stats.multivariate_t.logpdf(y, loc=mean, shape=cov, df=df))
        except Exception:
            sign, logdet = np.linalg.slogdet(cov)
            diff = y - mean
            sol = np.linalg.solve(cov, diff)
            mahal = diff @ sol
            from scipy.special import gammaln
            log_const = (
                gammaln((df + n) / 2.0) - gammaln(df / 2.0)
                - 0.5 * n * np.log(df * np.pi) - 0.5 * logdet
            )
            return float(log_const - 0.5 * (df + n) * np.log1p(mahal / df))

    def replay(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1) -> pd.DataFrame:
        self.reset()
        records = []
        records.append(self._traj_record())
        n = X.shape[0]
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            self.update(X[start:end], y[start:end])
            records.append(self._traj_record())
        return pd.DataFrame(records)

    def reset(self) -> None:
        self.mu = self.prior.mu.copy()
        self.lam = self.prior.lambda_mat.copy()
        self.a = float(self.prior.a)
        self.b = float(self.prior.b)
        self.n_seen = 0
        self.history = []
        self._snapshot()

    def clone(self) -> "OnlineConjugateBLR":
        return copy.deepcopy(self)

    def _snapshot(self) -> None:
        self.history.append({
            "n_seen": self.n_seen,
            "mu": self.mu.copy(),
            "a": self.a,
            "b": self.b,
        })

    def _traj_record(self) -> dict:
        cov_scale = self.b / self.a
        try:
            lam_inv = np.linalg.inv(self.lam)
        except np.linalg.LinAlgError:
            lam_inv = np.linalg.pinv(self.lam)
        std = np.sqrt(np.clip(cov_scale * np.diag(lam_inv), 0, None))
        df = 2.0 * self.a
        t_mult = float(stats.t.ppf(0.975, df))
        rec = {"n_seen": self.n_seen}
        for j, name in enumerate(self.feature_names):
            rec[f"{name}__mean"] = float(self.mu[j])
            rec[f"{name}__ci_lo"] = float(self.mu[j] - t_mult * std[j])
            rec[f"{name}__ci_hi"] = float(self.mu[j] + t_mult * std[j])
        return rec
