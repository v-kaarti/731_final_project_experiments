"""End-to-end pipeline: bake-off, Tier 1 + 3 + 4 fits, all figures."""

from __future__ import annotations

import json
import sys
import warnings
import time
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "analysis" / "src"
sys.path.insert(0, str(SRC))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from load_data import load_all  # noqa: E402
from rich_features import build_rich_features  # noqa: E402
from holdouts import (  # noqa: E402
    within_session_split, across_session_split, loso_onboarding_split,
    score_split, aggregate_scores,
)
from hierarchical_rich import (  # noqa: E402
    RichHierarchicalGibbs, posterior_mean_predict, FIXED_DEFAULTS,
)
from ml_baseline import GBMPredictor, default_feature_cols, feature_importance_table  # noqa: E402
from ddm_lite import fit_per_cell, bootstrap_modality_decomposition  # noqa: E402
import plots  # noqa: E402


OUT = ROOT / "data" / "derived"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, name: str) -> str:
    p = OUT / name
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(p.relative_to(ROOT))


def mean_predictor(train, test):
    g = train.groupby(["subject_id", "modality"])["log_rt_ms"].mean()
    grand = float(train["log_rt_ms"].mean())
    return np.array([g.get((row["subject_id"], row["modality"]), grand)
                     for _, row in test.iterrows()])


def linear_ols_simple(train, test):
    cols = ["intercept", "is_M2", "is_M3", "is_S02", "is_S03"]
    X = train[cols].to_numpy(dtype=float); y = train["log_rt_ms"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return test[cols].to_numpy(dtype=float) @ beta


def linear_ols_rich(train, test):
    cols = ["intercept", "is_M2", "is_M3", "is_S02", "is_S03",
            "isi_z", "isi_z2", "trial_pos_z", "is_session2",
            "S02_x_M2", "S02_x_M3", "S03_x_M2", "S03_x_M3",
            "prev_rt_z", "is_post_antic", "is_post_catch_fa", "is_post_catch_cr"]
    X = train[cols].to_numpy(dtype=float); y = train["log_rt_ms"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return test[cols].to_numpy(dtype=float) @ beta


def hier_bayes(train, test):
    sampler = RichHierarchicalGibbs(seed=0)
    trace = sampler.fit(train, n_draws=400, n_warmup=300, n_chains=2)
    return posterior_mean_predict(trace, test, log_scale=True)


def xgb_rich(train, test):
    gbm = GBMPredictor(feature_cols=default_feature_cols(),
                        target_col="log_rt_ms", n_estimators=400,
                        max_depth=4, learning_rate=0.05)
    return gbm.fit_predict(train, test)


MODELS = {
    "mean":         mean_predictor,
    "ols_simple":   linear_ols_simple,
    "ols_rich":     linear_ols_rich,
    "hier_bayes":   hier_bayes,
    "xgb":          xgb_rich,
}


def run_bakeoff(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_results: list[dict] = []
    aggregates: list[dict] = []

    protocols = [
        ("within_session", list(within_session_split(df))),
        ("across_session", list(across_session_split(df))),
        ("loso_onboarding", list(loso_onboarding_split(df))),
    ]
    for proto_name, splits in protocols:
        print(f"\n--- {proto_name} ({len(splits)} splits) ---")
        per_model: dict[str, list[dict]] = {m: [] for m in MODELS}
        for i, sp in enumerate(splits):
            for model_name, predict_fn in MODELS.items():
                sc = score_split(sp.train_idx, sp.test_idx, df, predict_fn,
                                  target_col="log_rt_ms")
                sc.update({"protocol": proto_name, "model": model_name,
                           "split_idx": i, **sp.meta})
                per_model[model_name].append(sc)
            if (i + 1) % max(1, len(splits) // 4) == 0:
                print(f"  {i+1}/{len(splits)}")
        for model_name, rows in per_model.items():
            all_results.extend(rows)
            agg = aggregate_scores(rows)
            agg.update({"protocol": proto_name, "model": model_name})
            aggregates.append(agg)

    per_split = pd.DataFrame(all_results)
    summary = pd.DataFrame(aggregates)

    loso_rows = per_split[per_split["protocol"] == "loso_onboarding"].copy()
    learning = (
        loso_rows.groupby(["model", "k_onboard"])
        .apply(lambda g: pd.Series({
            "rmse_ms": float(np.sqrt(np.average(g["rmse_ms"].pow(2), weights=g["n_test"]))),
            "mae_ms":  float(np.average(g["mae_ms"], weights=g["n_test"])),
            "n_test_total": int(g["n_test"].sum()),
            "n_splits": int(len(g)),
        }))
        .reset_index()
    )
    return per_split, summary, learning


def main() -> int:
    t_total = time.time()
    print("[1/6] loading data...")
    r = load_all(raw_dir=str(ROOT / "data" / "final"))
    rd = build_rich_features(r.raw, use_log_rt=True)
    df = rd.df
    go_clean = r.go_clean
    print(f"  n_trials = {len(df)} valid trials")

    fig_paths: dict[str, str] = {}

    print("\n[2/6] descriptive plots...")
    fig_paths["rt_distribution"] = save(plots.rt_distribution_per_modality(go_clean), "fig_rt_distribution.png")
    fig_paths["rt_by_subject"] = save(plots.rt_per_subject_per_modality(go_clean), "fig_rt_by_subject.png")
    fig_paths["learning_curve"] = save(plots.learning_curve(go_clean, bin_size=10), "fig_learning_curve.png")

    print("\n[3/6] bake-off across models and protocols...")
    per_split, summary, learning = run_bakeoff(df)
    per_split.to_csv(OUT / "bakeoff_per_split.csv", index=False)
    summary.to_csv(OUT / "bakeoff_summary.csv", index=False)
    learning.to_csv(OUT / "loso_learning_curve.csv", index=False)

    fig_paths["bakeoff_rmse"] = save(plots.bakeoff_bars(summary, metric="rmse_ms"), "fig_bakeoff_rmse.png")
    fig_paths["bakeoff_mae"] = save(plots.bakeoff_bars(summary, metric="mae_ms"), "fig_bakeoff_mae.png")
    fig_paths["loso_curve"] = save(plots.loso_learning_curve(learning), "fig_loso_learning.png")

    print("\n[4/6] Tier 1 rich hierarchical Bayes (full-data fit)...")
    sampler = RichHierarchicalGibbs(seed=0)
    trace = sampler.fit(df, n_draws=1500, n_warmup=1000, n_chains=4)
    summary_t1 = trace.summary()
    summary_t1.to_csv(OUT / "tier1_summary.csv", index=False)
    fig_paths["rich_forest"] = save(plots.rich_bayes_forest(summary_t1), "fig_rich_forest.png")

    print("\n[5/6] Tier 3 ex-Gaussian decomposition...")
    cell_fits = fit_per_cell(go_clean)
    cell_fits.to_csv(OUT / "exgaussian_per_cell.csv", index=False)
    deltas = bootstrap_modality_decomposition(go_clean, n_boot=400)
    deltas.to_csv(OUT / "exgaussian_deltas.csv", index=False)
    fig_paths["exg_decomposition"] = save(plots.exgaussian_decomposition(deltas),
                                            "fig_exgaussian_decomposition.png")

    print("\n[6/6] Tier 4 XGBoost (full-data fit) + feature importance...")
    gbm = GBMPredictor(feature_cols=default_feature_cols(),
                        target_col="log_rt_ms", n_estimators=600,
                        max_depth=4, learning_rate=0.05)
    full_model = gbm.fit_full(df)
    fi = feature_importance_table(full_model, gbm.feature_cols)
    fi.to_csv(OUT / "feature_importance.csv", index=False)
    fig_paths["feature_importance"] = save(plots.feature_importance_bar(fi, top_n=12),
                                             "fig_feature_importance.png")

    summary_pivot_rmse = summary.pivot(index="model", columns="protocol", values="rmse_ms").round(3)
    summary_pivot_mae = summary.pivot(index="model", columns="protocol", values="mae_ms").round(3)
    print("\n=== RMSE (ms) bake-off ===")
    print(summary_pivot_rmse.to_string())
    print("\n=== MAE (ms) bake-off ===")
    print(summary_pivot_mae.to_string())

    results = {
        "data": {
            "n_trials": int(len(df)),
            "n_subjects": int(df["subject_id"].nunique()),
            "n_modalities": int(df["modality"].nunique()),
            "n_sessions": int(df["session_key"].nunique()),
            "per_block_summary": r.summary.to_dict(orient="records"),
        },
        "bakeoff": {
            "rmse_pivot": summary_pivot_rmse.to_dict(orient="index"),
            "mae_pivot":  summary_pivot_mae.to_dict(orient="index"),
            "summary_long": summary.to_dict(orient="records"),
        },
        "loso_learning_curve": learning.to_dict(orient="records"),
        "tier1_hierarchical_bayes": {
            "fixed_effects": summary_t1[summary_t1["parameter"].str.startswith("beta_")]
                              .to_dict(orient="records"),
            "variance_components": summary_t1[summary_t1["parameter"].isin(
                ["tau_subj_int", "tau_subj_M2", "tau_subj_M3", "tau_sess", "sigma"]
            )].to_dict(orient="records"),
            "subject_random_effects": summary_t1[summary_t1["parameter"].str.startswith(("u0_", "uM2_", "uM3_"))]
                                       .to_dict(orient="records"),
            "n_draws": int(trace.n_draws),
            "n_chains": int(trace.n_chains),
        },
        "tier3_exgaussian": {
            "per_cell": cell_fits.to_dict(orient="records"),
            "modality_deltas": deltas.to_dict(orient="records"),
        },
        "tier4_xgb": {
            "feature_importance": fi.to_dict(orient="records"),
        },
        "figures": fig_paths,
    }

    out_json = OUT / "complex_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nwrote {out_json.relative_to(ROOT)}  (total runtime: {time.time() - t_total:.1f}s)")
    print(f"figures: {sorted(fig_paths.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
