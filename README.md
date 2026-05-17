# An Online Reaction Time Predictor for VR

Analysis pipeline and deployable online predictor for an N=3
within-subject reaction-time study across three input modalities:

- **M1** — 2D desktop, mouse left-click
- **M2** — 2D desktop, spacebar
- **M3** — Meta Quest VR, controller-trigger

The data-collection app lives in a **separate repository**. This repo
contains only the data, the models, and the deployable predictor library.

## What's here

- **`analysis/run_complex_pipeline.py`** — end-to-end batch pipeline.
  Loads data, builds rich features, runs all four model tiers across
  three holdout protocols, and writes every figure plus
  `complex_results.json`. Takes about 50 seconds.
- **`analysis/run_online_demo.py`** — produces `fig_online_onboarding.png`,
  the live-onboarding figure that shows the predictor folding in a
  held-out subject's trials one at a time.
- **`analysis/src/`** — model and feature-engineering modules, including
  `online_predictor.py` (the deployable `RichOnlinePredictor`).
- **`data/final/`** — the 14 cleaned per-block CSVs (1,540 trials).
- **`data/derived/`** — generated figures and numerical results.
  Regenerable from the pipeline.

## Quickstart

```bash
python analysis/run_complex_pipeline.py     # ~50 s; reproduces every number and figure
python analysis/run_online_demo.py          # regenerates fig_online_onboarding.png
```

The pipeline scripts assume they are run from the repo root. Paths are
relative to where the scripts live (`Path(__file__).resolve().parent.parent`),
so absolute-path invocation also works.

Dependencies: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`,
`statsmodels`, `xgboost`, `scikit-learn`.

## Models

| Tier | Model | Purpose |
| --- | --- | --- |
| 0 | per-cell mean predictor | floor baseline |
| 1a | OLS-simple (5 features) | trivial linear baseline |
| 1b | OLS-rich (17 features) | rich linear baseline |
| 1c | **Rich Hierarchical Bayes (Gibbs)** | interpretable headline + calibrated uncertainty |
| 3 | **Ex-Gaussian decomposition** | cognitive μ-vs-τ split |
| 4 | XGBoost | predictive ceiling |
| — | **`RichOnlinePredictor`** | deployment library: per-trial closed-form online updates |

The headline scientific finding is from Tier 3: across all three subjects
the M3-vs-M1 slowdown lives in `Δμ` (decision component), not in `Δτ`
(motor / lapse tail), with bootstrap CIs that exclude zero for every Δμ
and include zero for every Δτ.

## Module reference

| File | Role |
| --- | --- |
| `analysis/src/load_data.py` | CSV loader, schema + outcome normalization, exclusion rules |
| `analysis/src/features.py` | `DesignSpec`: subject-aware design helper used by `bayesian.py` |
| `analysis/src/rich_features.py` | 17-feature design-matrix builder |
| `analysis/src/holdouts.py` | within-session, across-session, LOSO holdout iterators |
| `analysis/src/plots.py` | figure helpers |
| `analysis/src/bayesian.py` | conjugate Normal-Inverse-Gamma online BLR core (`OnlineConjugateBLR`) |
| `analysis/src/hierarchical_rich.py` | Tier 1 hand-rolled hierarchical Gibbs sampler |
| `analysis/src/ddm_lite.py` | Tier 3 ex-Gaussian MLE + bootstrap decomposition |
| `analysis/src/ml_baseline.py` | Tier 4 XGBoost wrapper + feature-importance helper |
| `analysis/src/online_predictor.py` | `RichOnlinePredictor`: the deployment library |

## Using the online predictor as a library

`RichOnlinePredictor` is the deployable artifact. Typical lifecycle:

```python
import sys; sys.path.insert(0, "analysis/src")
from load_data import load_all
from online_predictor import RichOnlinePredictor

# Train on existing subjects (batch)
data = load_all("data/final").go_clean
predictor = RichOnlinePredictor(initial_subjects=["S01", "S02", "S03"])
predictor.fit_batch(data)

# Predict for a known subject
result = predictor.predict_rt(subject_id="S03", modality="M3", isi_ms=900)
print(result["median_ms"], result["ci_lo_ms"], result["ci_hi_ms"])

# Onboard a brand-new user, fold in trials one at a time
predictor.onboard_new_subject("S04")
predictor.update_one({"subject_id": "S04", "modality": "M1",
                      "rt_ms": 312, "isi_ms": 850, "trial_pos": 0})
# Predictions for S04 now reflect that trial; CI shrinks per update.
```

## Data schema

Each row in `data/final/*.csv` is one logged trial:

| Column | Type | Meaning |
| --- | --- | --- |
| `subject_id` | str | one of `S01`, `S02`, `S03` |
| `session_utc` | ISO ts | session start timestamp |
| `block_index` | int | 0..2 (one block per modality per session) |
| `modality` | str | one of `M1`, `M2`, `M3` |
| `trial_index_in_block` | int | 0..99 |
| `trial_kind` | str | `go` or `catch` |
| `isi_ms` | float | inter-stimulus interval in ms |
| `rt_ms` | float | reaction time in ms (−1 for non-`hit` outcomes) |
| `outcome` | str | `hit`, `miss`, `anticipation`, `correct_rejection`, `false_alarm` |

`load_data.load_all()` returns a `LoadResult` with three frames:

- `raw` — every row from every CSV with a `source_file` column
- `go_clean` — `go` trials with outcome `hit`, RT in `[100, 1500] ms`
- `summary` — per-`(subject, modality)` cell counts and median RT
