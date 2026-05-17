"""Plot helpers used by the analysis pipeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

MODALITY_ORDER = ["M1", "M2", "M3"]
MODALITY_LABELS = {
    "M1": "M1 — 2D mouse",
    "M2": "M2 — 2D spacebar",
    "M3": "M3 — VR trigger",
}


def rt_distribution_per_modality(go_clean: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.violinplot(
        data=go_clean,
        x="modality",
        y="rt_ms",
        order=MODALITY_ORDER,
        inner="quartile",
        cut=0,
        ax=ax,
    )
    ax.set_xticklabels([MODALITY_LABELS[m] for m in MODALITY_ORDER])
    ax.set_xlabel("Modality")
    ax.set_ylabel("Reaction Time (ms)")
    ax.set_title("RT distribution by modality (all subjects pooled)")
    fig.tight_layout()
    return fig


def rt_per_subject_per_modality(go_clean: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        data=go_clean,
        x="modality",
        y="rt_ms",
        hue="subject_id",
        order=MODALITY_ORDER,
        ax=ax,
    )
    ax.set_xlabel("Modality")
    ax.set_ylabel("Reaction Time (ms)")
    ax.set_title("RT per subject per modality")
    fig.tight_layout()
    return fig


def learning_curve(go_clean: pd.DataFrame, bin_size: int = 10) -> plt.Figure:
    df = go_clean.copy()
    df["bin"] = (df["trial_index_in_block"] // bin_size) * bin_size
    agg = (df.groupby(["subject_id", "modality", "bin"])["rt_ms"]
             .mean().reset_index())
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.lineplot(
        data=agg, x="bin", y="rt_ms", hue="modality", style="subject_id",
        markers=True, ax=ax,
    )
    ax.set_xlabel(f"Trial index in block (binned by {bin_size})")
    ax.set_ylabel("Mean RT (ms)")
    ax.set_title("Within-block learning / fatigue")
    fig.tight_layout()
    return fig


def coefficient_forest(per_subject: pd.DataFrame) -> plt.Figure:
    df = per_subject[per_subject["term"].isin(["is_M2", "is_M3"])].copy()
    df["label"] = df["subject_id"] + " :: " + df["term"]
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(df) + 2))
    y = np.arange(len(df))
    ax.errorbar(
        df["coef"], y,
        xerr=[df["coef"] - df["ci_lo"], df["ci_hi"] - df["coef"]],
        fmt="o",
    )
    ax.axvline(0, linestyle="--", linewidth=1, color="grey")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Coefficient (ms relative to M1)")
    ax.set_title("Per-subject OLS coefficients with 95% CIs")
    fig.tight_layout()
    return fig


def posterior_trajectory(trajectory: pd.DataFrame,
                         features_to_plot: list[str] | None = None) -> plt.Figure:
    if features_to_plot is None:
        suffix = "__mean"
        features_to_plot = [c[: -len(suffix)] for c in trajectory.columns if c.endswith(suffix)]
    n = len(features_to_plot)
    fig, axes = plt.subplots(n, 1, figsize=(8, 2.5 * n), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], features_to_plot):
        x = trajectory["n_seen"].to_numpy()
        mean = trajectory[f"{name}__mean"].to_numpy()
        lo = trajectory[f"{name}__ci_lo"].to_numpy()
        hi = trajectory[f"{name}__ci_hi"].to_numpy()
        ax.plot(x, mean, color="C0", label="posterior mean")
        ax.fill_between(x, lo, hi, color="C0", alpha=0.2, label="95% credible band")
        ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_ylabel(f"{name} (ms)")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("trials observed")
    fig.suptitle("Posterior trajectory: online Bayesian Linear Regression")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def predictive_interval_per_modality(predictions: pd.DataFrame) -> plt.Figure:
    df = predictions.copy()
    df["label"] = df["subject_id"] + " :: " + df["modality"]
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(df) + 2))
    y = np.arange(len(df))
    ax.errorbar(
        df["mean"], y,
        xerr=[df["mean"] - df["ci_lo"], df["ci_hi"] - df["mean"]],
        fmt="o",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Predicted RT (ms), 95% credible interval")
    ax.set_title("Posterior predictive RT per (subject, modality)")
    fig.tight_layout()
    return fig


def exgaussian_decomposition(deltas: pd.DataFrame) -> plt.Figure:
    df = deltas.copy()
    df["label"] = df["subject_id"] + " " + df["modality_contrast"]
    df = df.sort_values(["modality_contrast", "subject_id"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(df))
    h = 0.35
    ax.barh(y - h / 2, df["delta_mu"], height=h,
            xerr=[df["delta_mu"] - df["delta_mu_ci_lo"], df["delta_mu_ci_hi"] - df["delta_mu"]],
            label=r"$\Delta\mu$ (decision)", color="C0", capsize=3)
    ax.barh(y + h / 2, df["delta_tau"], height=h,
            xerr=[df["delta_tau"] - df["delta_tau_ci_lo"], df["delta_tau_ci_hi"] - df["delta_tau"]],
            label=r"$\Delta\tau$ (motor/lapse tail)", color="C3", capsize=3)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Shift relative to M1 (ms), 95% bootstrap CI")
    ax.set_title("Ex-Gaussian decomposition: where does modality slow RT?")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def loso_learning_curve(learning: pd.DataFrame, *, models_to_show: list[str] | None = None) -> plt.Figure:
    df = learning.copy()
    if models_to_show is not None:
        df = df[df["model"].isin(models_to_show)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, g in df.groupby("model"):
        g = g.sort_values("k_onboard")
        ax.plot(g["k_onboard"], g["rmse_ms"], "-o", label=model)
    ax.set_xlabel("Onboarding trials observed (k)")
    ax.set_ylabel("Held-out RMSE (ms)")
    ax.set_title("Leave-one-subject-out learning curve")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def bakeoff_bars(summary: pd.DataFrame, *, metric: str = "rmse_ms") -> plt.Figure:
    pivot = summary.pivot(index="model", columns="protocol", values=metric).round(2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel(metric + " (ms)")
    ax.set_xlabel("model")
    ax.set_title(f"Model bake-off: {metric} across holdout protocols")
    ax.legend(title="protocol", fontsize=9)
    for x_label in ax.get_xticklabels():
        x_label.set_rotation(0)
    fig.tight_layout()
    return fig


def feature_importance_bar(fi: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    df = fi.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(df) + 1.5))
    ax.barh(df["feature"], df["gain"], color="C2")
    ax.set_xlabel("XGBoost gain")
    ax.set_title(f"Top-{top_n} predictive features (XGBoost gain)")
    fig.tight_layout()
    return fig


def rich_bayes_forest(summary: pd.DataFrame, *, log_scale: bool = True,
                       exclude_intercept: bool = True) -> plt.Figure:
    keep = summary[summary["parameter"].str.startswith("beta_")].copy()
    keep["feature"] = keep["parameter"].str.replace("beta_", "", regex=False)
    if exclude_intercept:
        keep = keep[keep["feature"] != "intercept"]
    keep = keep.sort_values("mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(keep) + 1.5))
    y = np.arange(len(keep))
    ax.errorbar(
        keep["mean"], y,
        xerr=[keep["mean"] - keep["ci_lo"], keep["ci_hi"] - keep["mean"]],
        fmt="o", color="C0", capsize=3,
    )
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(keep["feature"])
    label = "log-RT" if log_scale else "RT (ms)"
    suffix = " (intercept excluded)" if exclude_intercept else ""
    ax.set_xlabel(f"Posterior mean +/- 95% CI ({label} units)")
    ax.set_title("Tier 1 rich hierarchical Bayes: fixed effects" + suffix)
    fig.tight_layout()
    return fig


def gibbs_posterior_kde(samples: pd.DataFrame,
                        parameters: list[str]) -> plt.Figure:
    n = len(parameters)
    fig, axes = plt.subplots(n, 1, figsize=(7, 2.2 * n), squeeze=False)
    for ax, p in zip(axes[:, 0], parameters):
        sns.kdeplot(samples[p], ax=ax, fill=True)
        ax.axvline(samples[p].mean(), color="black", linestyle="--", linewidth=0.8,
                   label=f"mean = {samples[p].mean():.2f}")
        ax.set_xlabel(p)
        ax.legend(fontsize=8)
    fig.suptitle("Gibbs posterior densities (chains pooled)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
