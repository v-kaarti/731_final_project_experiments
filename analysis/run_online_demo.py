"""Generate fig_online_onboarding.png by replaying a held-out subject's trials."""

from __future__ import annotations

import sys
import warnings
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
from online_predictor import RichOnlinePredictor  # noqa: E402


OUT = ROOT / "data" / "derived"


def main(held_out: str = "S03") -> int:
    r = load_all(raw_dir=str(ROOT / "data" / "final"))
    raw = r.raw
    train = raw[raw["subject_id"] != held_out]
    held = (
        raw[(raw["subject_id"] == held_out)
            & (raw["trial_kind"] == "go")
            & (raw["outcome"] == "hit")]
        .sort_values(["session_utc", "block_index", "trial_index_in_block"])
        .reset_index(drop=True)
    )
    print(f"training on {train['subject_id'].nunique()} subjects "
          f"({len(train)} trials); replaying {held_out}'s {len(held)} hits")

    p = RichOnlinePredictor(initial_subjects=sorted(train["subject_id"].unique().tolist()))
    p.fit_batch(train)
    print(f"after batch train: n_seen={p.n_seen}, features={p.n_features()}")

    p.onboard_new_subject(held_out)
    print(f"onboarded {held_out}: features={p.n_features()}")

    rows = []
    prev_rt = None
    prev_outcome = None
    subj_feature = f"is_subj_{held_out}"
    for i, row in held.iterrows():
        pred = p.predict_rt(
            subject_id=held_out, modality=row["modality"],
            isi_ms=row.get("isi_ms"),
            trial_pos=row.get("trial_index_in_block"),
            prev_rt_ms=prev_rt, prev_outcome=prev_outcome,
            is_session2=False,
        )
        ct = p.coefficient_table().set_index("feature")
        subj_coef_mean = float(ct.loc[subj_feature, "mean"])
        subj_coef_lo   = float(ct.loc[subj_feature, "ci_lo"])
        subj_coef_hi   = float(ct.loc[subj_feature, "ci_hi"])
        rows.append({
            "trial": i, "modality": row["modality"],
            "true_rt_ms": float(row["rt_ms"]),
            "pred_median_ms": pred["median_ms"],
            "pred_ci_lo_ms": pred["ci_lo_ms"],
            "pred_ci_hi_ms": pred["ci_hi_ms"],
            "subj_coef_mean": subj_coef_mean,
            "subj_coef_ci_lo": subj_coef_lo,
            "subj_coef_ci_hi": subj_coef_hi,
            "n_seen": pred["n_seen"],
        })
        p.update_one({
            "subject_id": held_out, "modality": row["modality"],
            "rt_ms": float(row["rt_ms"]),
            "isi_ms": row.get("isi_ms"),
            "trial_pos": row.get("trial_index_in_block"),
            "prev_rt_ms": prev_rt, "prev_outcome": prev_outcome,
            "is_session2": False,
        })
        prev_rt = float(row["rt_ms"])
        prev_outcome = "hit"

    df = pd.DataFrame(rows)
    df["abs_err_ms"] = (df["pred_median_ms"] - df["true_rt_ms"]).abs()
    df["pred_ci_width_ms"] = df["pred_ci_hi_ms"] - df["pred_ci_lo_ms"]
    df["subj_ci_width"] = df["subj_coef_ci_hi"] - df["subj_coef_ci_lo"]
    df.to_csv(OUT / "online_onboarding.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)

    ax = axes[0]
    ax.plot(df["trial"], df["subj_coef_mean"], "-", color="C0",
            label=rf"posterior mean ($u_{{{held_out}}}$)")
    ax.fill_between(df["trial"], df["subj_coef_ci_lo"], df["subj_coef_ci_hi"],
                     color="C0", alpha=0.2, label="95% credible interval")
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_ylabel(rf"posterior over $u_{{{held_out}}}$ (log-RT units)")
    ax.set_title(
        f"Online onboarding of held-out subject {held_out}: "
        f"model trained on other two subjects, then folds in {held_out}'s trials one by one"
    )
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    ax.plot(df["trial"], df["true_rt_ms"], ".", color="grey",
            alpha=0.45, markersize=3.5, label="observed RT")
    ax.plot(df["trial"], df["pred_median_ms"], "-", color="C0",
            label="predicted median RT")
    ax.set_ylabel("Reaction time (ms)")
    ax.set_xlabel(f"trials observed from {held_out}")
    ax.set_ylim(0, max(df["true_rt_ms"].quantile(0.99),
                        df["pred_median_ms"].quantile(0.99)) + 50)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "fig_online_onboarding.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    init_w = df["subj_ci_width"].iloc[0]
    final_w = df["subj_ci_width"].iloc[-1]
    print(f"wrote {OUT / 'fig_online_onboarding.png'}")
    print(f"  subject-coefficient CI width: {init_w:.3f} -> {final_w:.3f} "
          f"({100 * final_w / init_w:.1f}% of initial)")
    print(f"  shrinkage factor: {init_w / final_w:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
