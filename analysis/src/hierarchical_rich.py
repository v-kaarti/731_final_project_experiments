"""Tier 1: rich hierarchical Bayesian regression on log RT, fit with Gibbs sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


FIXED_DEFAULTS: tuple[str, ...] = (
    "intercept",
    "is_M2", "is_M3",
    "isi_z", "isi_z2",
    "trial_pos_z",
    "is_session2",
    "prev_rt_z",
    "is_post_antic", "is_post_catch_fa", "is_post_catch_cr",
)


@dataclass
class RichHyperPrior:
    mu_intercept: float = float(np.log(250.0))
    tau_intercept: float = 1.0
    tau_fixed: float = 1.0

    a_tau_subj: float = 2.0
    b_tau_subj: float = 0.15 ** 2 * (2.0 + 1.0)

    a_tau_sess: float = 2.0
    b_tau_sess: float = 0.05 ** 2 * (2.0 + 1.0)

    a_sigma: float = 3.0
    b_sigma: float = 0.20 ** 2 * (3.0 + 1.0)


@dataclass
class RichTrace:
    samples: pd.DataFrame
    fixed_names: list[str]
    subject_ids: list[str]
    session_keys: list[str]
    n_chains: int
    n_draws: int

    def summary(self, hdi_prob: float = 0.95) -> pd.DataFrame:
        cols = [c for c in self.samples.columns if c not in ("chain", "draw")]
        rows = []
        lo_q = (1.0 - hdi_prob) / 2.0
        hi_q = 1.0 - lo_q
        for c in cols:
            x = self.samples[c].to_numpy()
            rows.append({
                "parameter": c,
                "mean": float(np.mean(x)),
                "std": float(np.std(x, ddof=1)),
                "ci_lo": float(np.quantile(x, lo_q)),
                "ci_hi": float(np.quantile(x, hi_q)),
                "rhat": _rhat(self.samples, c, self.n_chains),
                "ess": _ess(self.samples, c, self.n_chains),
            })
        return pd.DataFrame(rows)


class RichHierarchicalGibbs:
    def __init__(
        self,
        hyper: RichHyperPrior | None = None,
        fixed_cols: Sequence[str] = FIXED_DEFAULTS,
        seed: int = 0,
    ):
        self.hyper = hyper or RichHyperPrior()
        self.fixed_cols = list(fixed_cols)
        self.seed = seed

    def fit(self, df: pd.DataFrame, n_draws: int = 1500, n_warmup: int = 1000,
            n_chains: int = 4) -> RichTrace:
        h = self.hyper
        df = df.reset_index(drop=True)

        present_cols = [c for c in self.fixed_cols if c in df.columns]
        missing = [c for c in self.fixed_cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing fixed-effect columns: {missing}")
        X = df[present_cols].to_numpy(dtype=float)
        y = df["log_rt_ms"].to_numpy(dtype=float)
        n_obs, n_fix = X.shape

        subject_ids = sorted(df["subject_id"].unique().tolist())
        session_keys = sorted(df["session_key"].unique().tolist())
        n_subj = len(subject_ids)
        n_sess = len(session_keys)

        subj_to_idx = {s: i for i, s in enumerate(subject_ids)}
        sess_to_idx = {s: i for i, s in enumerate(session_keys)}
        s_idx = df["subject_id"].map(subj_to_idx).to_numpy()
        v_idx = df["session_key"].map(sess_to_idx).to_numpy()
        is_m2 = df["is_M2"].to_numpy(dtype=float)
        is_m3 = df["is_M3"].to_numpy(dtype=float)

        Z = np.zeros((n_obs, 3 * n_subj))
        for t in range(n_obs):
            base = 3 * s_idx[t]
            Z[t, base + 0] = 1.0
            Z[t, base + 1] = is_m2[t]
            Z[t, base + 2] = is_m3[t]

        idx_by_subject = [np.where(s_idx == i)[0] for i in range(n_subj)]
        idx_by_session = [np.where(v_idx == i)[0] for i in range(n_sess)]
        n_by_session = np.array([len(ix) for ix in idx_by_session], dtype=float)

        beta_prior_mean = np.zeros(n_fix)
        beta_prior_var = np.full(n_fix, h.tau_fixed ** 2)
        if "intercept" in present_cols:
            j = present_cols.index("intercept")
            beta_prior_mean[j] = h.mu_intercept
            beta_prior_var[j] = h.tau_intercept ** 2
        beta_prior_prec = np.diag(1.0 / beta_prior_var)

        XtX = X.T @ X

        all_chains: list[pd.DataFrame] = []
        for chain in range(n_chains):
            rng = np.random.default_rng(self.seed + chain * 7919)

            beta = rng.normal(loc=beta_prior_mean, scale=np.sqrt(beta_prior_var))
            u = rng.normal(scale=0.1, size=(n_subj, 3))
            w = rng.normal(scale=0.05, size=n_sess)
            sigma2 = float(stats.invgamma.rvs(a=h.a_sigma, scale=h.b_sigma, random_state=rng))
            tau_subj2 = np.array([
                float(stats.invgamma.rvs(a=h.a_tau_subj, scale=h.b_tau_subj, random_state=rng))
                for _ in range(3)
            ])
            tau_sess2 = float(stats.invgamma.rvs(a=h.a_tau_sess, scale=h.b_tau_sess, random_state=rng))

            records = []
            total = n_warmup + n_draws

            def predict_random_effects():
                u_eff = u[s_idx, 0] + u[s_idx, 1] * is_m2 + u[s_idx, 2] * is_m3
                w_eff = w[v_idx]
                return u_eff + w_eff

            for it in range(total):
                re_eff = predict_random_effects()
                y_resid = y - re_eff
                lam_post = beta_prior_prec + XtX / sigma2
                rhs = beta_prior_prec @ beta_prior_mean + (X.T @ y_resid) / sigma2
                cov_post = np.linalg.inv(lam_post)
                mu_post = cov_post @ rhs
                beta = rng.multivariate_normal(mu_post, cov_post)

                Xb = X @ beta

                w_eff = w[v_idx]
                resid_minus_u = y - Xb - w_eff
                tau_diag = np.diag(1.0 / tau_subj2)
                for s in range(n_subj):
                    ix = idx_by_subject[s]
                    Zs = np.column_stack([
                        np.ones(len(ix)), is_m2[ix], is_m3[ix],
                    ])
                    prec_s = tau_diag + (Zs.T @ Zs) / sigma2
                    rhs_s = (Zs.T @ resid_minus_u[ix]) / sigma2
                    cov_s = np.linalg.inv(prec_s)
                    mu_s = cov_s @ rhs_s
                    u[s] = rng.multivariate_normal(mu_s, cov_s)

                u_eff = u[s_idx, 0] + u[s_idx, 1] * is_m2 + u[s_idx, 2] * is_m3
                resid_minus_w = y - Xb - u_eff
                for k in range(n_sess):
                    ix = idx_by_session[k]
                    sum_resid = float(resid_minus_w[ix].sum())
                    prec_k = 1.0 / tau_sess2 + n_by_session[k] / sigma2
                    mean_k = (sum_resid / sigma2) / prec_k
                    w[k] = rng.normal(loc=mean_k, scale=1.0 / np.sqrt(prec_k))

                for j in range(3):
                    a_post = h.a_tau_subj + n_subj / 2.0
                    b_post = h.b_tau_subj + 0.5 * float(np.sum(u[:, j] ** 2))
                    tau_subj2[j] = float(stats.invgamma.rvs(a=a_post, scale=b_post, random_state=rng))

                a_post = h.a_tau_sess + n_sess / 2.0
                b_post = h.b_tau_sess + 0.5 * float(np.sum(w ** 2))
                tau_sess2 = float(stats.invgamma.rvs(a=a_post, scale=b_post, random_state=rng))

                resid = y - Xb - predict_random_effects()
                a_post = h.a_sigma + n_obs / 2.0
                b_post = h.b_sigma + 0.5 * float(np.sum(resid ** 2))
                sigma2 = float(stats.invgamma.rvs(a=a_post, scale=b_post, random_state=rng))

                if it >= n_warmup:
                    rec = {"chain": chain, "draw": it - n_warmup}
                    for j, name in enumerate(present_cols):
                        rec[f"beta_{name}"] = float(beta[j])
                    for s, sid in enumerate(subject_ids):
                        rec[f"u0_{sid}"] = float(u[s, 0])
                        rec[f"uM2_{sid}"] = float(u[s, 1])
                        rec[f"uM3_{sid}"] = float(u[s, 2])
                    for k, key in enumerate(session_keys):
                        rec[f"w_{key}"] = float(w[k])
                    rec["tau_subj_int"] = float(np.sqrt(tau_subj2[0]))
                    rec["tau_subj_M2"] = float(np.sqrt(tau_subj2[1]))
                    rec["tau_subj_M3"] = float(np.sqrt(tau_subj2[2]))
                    rec["tau_sess"] = float(np.sqrt(tau_sess2))
                    rec["sigma"] = float(np.sqrt(sigma2))
                    records.append(rec)

            all_chains.append(pd.DataFrame.from_records(records))

        samples = pd.concat(all_chains, ignore_index=True)
        return RichTrace(
            samples=samples,
            fixed_names=present_cols,
            subject_ids=subject_ids,
            session_keys=session_keys,
            n_chains=n_chains,
            n_draws=n_draws,
        )


def posterior_mean_predict(
    trace: RichTrace,
    test_df: pd.DataFrame,
    *,
    log_scale: bool = True,
) -> np.ndarray:
    samples = trace.samples
    means = samples.mean(axis=0)

    pred = np.zeros(len(test_df), dtype=float)
    fixed_terms = np.zeros(len(test_df), dtype=float)
    for name in trace.fixed_names:
        beta_mean = float(means[f"beta_{name}"])
        if name == "intercept":
            fixed_terms += beta_mean
        else:
            fixed_terms += beta_mean * test_df[name].to_numpy(dtype=float)

    for i, (_, row) in enumerate(test_df.reset_index(drop=True).iterrows()):
        sid = row["subject_id"]
        m_is_M2 = float(row["is_M2"])
        m_is_M3 = float(row["is_M3"])
        u0 = float(means.get(f"u0_{sid}", 0.0))
        uM2 = float(means.get(f"uM2_{sid}", 0.0))
        uM3 = float(means.get(f"uM3_{sid}", 0.0))
        sess_key = row.get("session_key", "")
        w_session = float(means.get(f"w_{sess_key}", 0.0))
        pred[i] = fixed_terms[i] + u0 + uM2 * m_is_M2 + uM3 * m_is_M3 + w_session

    if not log_scale:
        return np.exp(pred)
    return pred


def _split_chain_values(samples: pd.DataFrame, col: str, n_chains: int) -> list[np.ndarray]:
    return [samples.loc[samples["chain"] == c, col].to_numpy() for c in range(n_chains)]


def _rhat(samples: pd.DataFrame, col: str, n_chains: int) -> float:
    if n_chains < 2:
        return float("nan")
    chains = _split_chain_values(samples, col, n_chains)
    n = min(len(c) for c in chains)
    if n < 4:
        return float("nan")
    chains = np.stack([c[:n] for c in chains], axis=0)
    means = chains.mean(axis=1)
    grand_mean = means.mean()
    B = n / (n_chains - 1) * np.sum((means - grand_mean) ** 2)
    W = np.mean(np.var(chains, axis=1, ddof=1))
    var_hat = (n - 1) / n * W + B / n
    if W <= 0:
        return float("nan")
    return float(np.sqrt(var_hat / W))


def _ess(samples: pd.DataFrame, col: str, n_chains: int, max_lag: int = 50) -> float:
    chains = _split_chain_values(samples, col, n_chains)
    n = min(len(c) for c in chains)
    if n < 4:
        return float("nan")
    total = 0.0
    for c in chains:
        x = c[:n] - c[:n].mean()
        denom = float(np.dot(x, x))
        if denom <= 0:
            continue
        rho_sum = 0.0
        for lag in range(1, min(max_lag, n - 1)):
            rho = float(np.dot(x[:-lag], x[lag:])) / denom
            if rho < 0.05:
                break
            rho_sum += rho
        total += n / (1.0 + 2.0 * rho_sum)
    return float(total)
