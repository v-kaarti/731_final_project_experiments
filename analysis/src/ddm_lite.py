"""Tier 3: ex-Gaussian decomposition of RT (mu = decision, tau = motor / lapse)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import optimize, special


def exgaussian_logpdf(x: np.ndarray, mu: float, sigma: float, tau: float) -> np.ndarray:
    z = (x - mu) / sigma - sigma / tau
    log_main = (-np.log(tau) + (sigma * sigma) / (2.0 * tau * tau) - (x - mu) / tau)
    log_cdf = special.log_ndtr(z)
    return log_main + log_cdf


def _neg_ll(params: np.ndarray, x: np.ndarray) -> float:
    log_mu, log_sigma, log_tau = params
    mu = np.exp(log_mu)
    sigma = np.exp(log_sigma)
    tau = np.exp(log_tau)
    ll = exgaussian_logpdf(x, mu, sigma, tau).sum()
    if not np.isfinite(ll):
        return 1e10
    return -ll


@dataclass
class ExGaussianFit:
    mu: float
    sigma: float
    tau: float
    n: int
    log_lik: float
    aic: float
    converged: bool


def fit_exgaussian(rts: np.ndarray, *, x0: tuple[float, float, float] | None = None) -> ExGaussianFit:
    x = np.asarray(rts, dtype=float)
    x = x[(x > 0) & np.isfinite(x)]
    if len(x) < 10:
        return ExGaussianFit(mu=float("nan"), sigma=float("nan"), tau=float("nan"),
                              n=len(x), log_lik=float("nan"), aic=float("nan"),
                              converged=False)

    if x0 is None:
        med = float(np.median(x))
        x0 = (np.log(max(med - 30.0, 30.0)),
              np.log(max(np.std(x) * 0.5, 5.0)),
              np.log(max(30.0, np.std(x) * 0.5)))

    res = optimize.minimize(
        _neg_ll, x0=np.array(x0, dtype=float), args=(x,),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000},
    )
    log_mu, log_sigma, log_tau = res.x
    mu, sigma, tau = float(np.exp(log_mu)), float(np.exp(log_sigma)), float(np.exp(log_tau))
    ll = -float(res.fun)
    aic = 2 * 3 - 2 * ll
    return ExGaussianFit(mu=mu, sigma=sigma, tau=tau, n=int(len(x)),
                          log_lik=ll, aic=aic, converged=bool(res.success))


def fit_per_cell(
    df: pd.DataFrame,
    rt_col: str = "rt_ms",
    cell_cols: Sequence[str] = ("subject_id", "modality"),
) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(list(cell_cols)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rts = g[rt_col].to_numpy(dtype=float)
        fit = fit_exgaussian(rts)
        rec = {col: val for col, val in zip(cell_cols, keys)}
        rec.update({
            "n": fit.n, "mu": fit.mu, "sigma": fit.sigma, "tau": fit.tau,
            "log_lik": fit.log_lik, "aic": fit.aic, "converged": fit.converged,
            "median_rt": float(np.median(rts)),
            "mean_rt": float(np.mean(rts)),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def bootstrap_modality_decomposition(
    df: pd.DataFrame,
    *,
    n_boot: int = 500,
    rt_col: str = "rt_ms",
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = sorted(df["subject_id"].unique())
    deltas = []
    for sid in subjects:
        sub = df[df["subject_id"] == sid]
        for mod in ("M2", "M3"):
            x_ref = sub.loc[sub["modality"] == "M1", rt_col].to_numpy(dtype=float)
            x_alt = sub.loc[sub["modality"] == mod, rt_col].to_numpy(dtype=float)
            if len(x_ref) < 20 or len(x_alt) < 20:
                continue
            ref_fit = fit_exgaussian(x_ref)
            alt_fit = fit_exgaussian(x_alt)
            boot_mu, boot_sigma, boot_tau, boot_mean = [], [], [], []
            for _ in range(n_boot):
                idx_r = rng.choice(len(x_ref), size=len(x_ref), replace=True)
                idx_a = rng.choice(len(x_alt), size=len(x_alt), replace=True)
                r_fit = fit_exgaussian(x_ref[idx_r])
                a_fit = fit_exgaussian(x_alt[idx_a])
                boot_mu.append(a_fit.mu - r_fit.mu)
                boot_sigma.append(a_fit.sigma - r_fit.sigma)
                boot_tau.append(a_fit.tau - r_fit.tau)
                boot_mean.append(np.mean(x_alt[idx_a]) - np.mean(x_ref[idx_r]))
            deltas.append({
                "subject_id": sid,
                "modality_contrast": f"{mod}-M1",
                "delta_mu": float(np.mean(boot_mu)),
                "delta_mu_ci_lo": float(np.quantile(boot_mu, 0.025)),
                "delta_mu_ci_hi": float(np.quantile(boot_mu, 0.975)),
                "delta_sigma": float(np.mean(boot_sigma)),
                "delta_sigma_ci_lo": float(np.quantile(boot_sigma, 0.025)),
                "delta_sigma_ci_hi": float(np.quantile(boot_sigma, 0.975)),
                "delta_tau": float(np.mean(boot_tau)),
                "delta_tau_ci_lo": float(np.quantile(boot_tau, 0.025)),
                "delta_tau_ci_hi": float(np.quantile(boot_tau, 0.975)),
                "delta_mean": float(np.mean(boot_mean)),
                "ref_mu": ref_fit.mu, "alt_mu": alt_fit.mu,
                "ref_tau": ref_fit.tau, "alt_tau": alt_fit.tau,
            })
    return pd.DataFrame(deltas)
