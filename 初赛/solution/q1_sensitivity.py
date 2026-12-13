
"""Label-aggregation and fixed-model weight-regularization sensitivities for Q1.

Run from the project root with ``.venv/Scripts/python.exe solution/q1_sensitivity.py``.
This script does not fit or alter Q1 models. It reuses saved inner OOF predictions,
outer family predictions, and the existing beer-level split masks.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, r2_score

from common import ARTIFACTS, FIGURES, TABLES, grade_metrics, savefig, set_style
from data import ROOT as PROJECT_ROOT, _raw_sensory_path, load_data

LAMBDAS = (0.0, 0.05, 0.15, 0.5, 1.0)
GLOBAL_LAMBDA = 0.015  # Fixed to the preregistered Q1 value; only target shrinkage varies.


def _half_up(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(np.asarray(values, dtype=float) + 0.5), 0, 6).astype(np.int8)


# 按离散等级频数计算中位数，偶数样本取中间两值的均值。
def _weighted_median(counts: np.ndarray) -> np.ndarray:
    """Median of discrete grades; for even counts average the two middle grades."""
    counts = np.asarray(counts, dtype=np.int64)
    n = counts.sum(axis=-1)
    if np.any(n <= 0):
        raise ValueError("Each beer-attribute pair must contain at least one rating")
    cum = np.cumsum(counts, axis=-1)
    lower_pos = (n - 1) // 2
    upper_pos = n // 2
    grades = np.arange(counts.shape[-1], dtype=float)
    lower = (cum > lower_pos[..., None]).argmax(axis=-1)
    upper = (cum > upper_pos[..., None]).argmax(axis=-1)
    return (lower.astype(float) + upper.astype(float)) / 2.0


# 先汇总同一品鉴员的重复记录，再对品鉴员等权平均。
def _equal_taster_means(data: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """First average repeated rows within beer×taster, then average tasters equally."""
    aliases = {"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity"}
    targets = data["target_names"].astype(str).tolist()
    raw = pd.read_csv(_raw_sensory_path(), encoding="cp1252").rename(columns=aliases)
    if any(target not in raw.columns for target in targets):
        raise ValueError("Author raw rating file lacks one or more expected sensory targets")
    beer_taster = raw.groupby(["beer_name", "taster"], sort=True)[targets].mean()
    equal_by_beer = beer_taster.groupby(level="beer_name", sort=True).mean()
    mapping = pd.read_csv(TABLES / "raw_beer_mapping.csv")
    row_map = dict(
        zip(
            mapping["anonymous_beer_name"].astype(int),
            mapping["official_attachment_row_1based"].astype(int) - 1,
        )
    )
    if set(equal_by_beer.index.astype(int)) != set(row_map):
        raise ValueError("Raw beer_name set differs from the audited unique mapping")
    aligned = np.empty((len(data["beers"]), len(targets)), dtype=float)
    raters_per_beer = raw.groupby("beer_name")["taster"].nunique()
    records_per_beer = raw.groupby("beer_name").size()
    for anon_id, values in equal_by_beer.iterrows():
        aligned[row_map[int(anon_id)]] = values.to_numpy(float)
    repeated_beer_taster_pairs = int((raw.groupby(["beer_name", "taster"]).size() > 1).sum())
    multiple_date_beers = int((raw.groupby("beer_name")["date"].nunique() > 1).sum())
    stats = {
        "weighting": "first average repeated records within beer_name×taster, then arithmetic mean across unique tasters",
        "raw_rows": int(len(raw)),
        "unique_beers": int(raw.beer_name.nunique()),
        "unique_tasters": int(raw.taster.nunique()),
        "beer_taster_pairs_with_multiple_records": repeated_beer_taster_pairs,
        "beers_with_multiple_dates": multiple_date_beers,
        "records_per_beer_min_median_max": [
            int(records_per_beer.min()),
            float(records_per_beer.median()),
            int(records_per_beer.max()),
        ],
        "unique_tasters_per_beer_min_median_max": [
            int(raters_per_beer.min()),
            float(raters_per_beer.median()),
            int(raters_per_beer.max()),
        ],
    }
    return aligned, stats


def _distribution_row(
    name: str,
    unit: str,
    values: np.ndarray,
    counts: np.ndarray,
    agreement: np.ndarray | None = None,
    tie_count: int | None = None,
    median_tie_count: int | None = None,
) -> dict:
    bins = np.bincount(np.asarray(values, dtype=int).ravel(), minlength=7)
    n = int(bins.sum())
    row = {"method": name, "unit": unit, "n": n}
    for grade in range(7):
        row[f"grade_{grade}_count"] = int(bins[grade])
        row[f"grade_{grade}_share"] = float(bins[grade] / max(n, 1))
    row["mean_grade"] = float(np.mean(values))
    row["exact_agreement_vs_mean_consensus"] = (
        float(np.mean(agreement == 0)) if agreement is not None else np.nan
    )
    row["within1_agreement_vs_mean_consensus"] = (
        float(np.mean(np.abs(agreement) <= 1)) if agreement is not None else np.nan
    )
    row["mae_vs_mean_consensus"] = (
        float(np.mean(np.abs(agreement))) if agreement is not None else np.nan
    )
    row["tied_mode_cells"] = int(tie_count) if tie_count is not None else np.nan
    row["half_grade_median_cells"] = (
        int(median_tie_count) if median_tie_count is not None else np.nan
    )
    return row


# 比较不同评分聚合方式与原标签之间的差异。
def label_aggregation_sensitivity(
    data: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    counts = np.asarray(data["grade_counts"], dtype=np.int64)
    y_raw = np.asarray(data["y_raw"], dtype=float)
    y_grade = np.asarray(data["y_grade"], dtype=np.int8)
    target_names = data["target_names"].astype(str)
    if counts.shape != (250, 50, 7) or y_raw.shape != (250, 50) or y_grade.shape != (250, 50):
        raise ValueError(
            f"Unexpected raw-rating aggregation shapes: {counts.shape}, {y_raw.shape}, {y_grade.shape}"
        )
    if not np.array_equal(y_grade, _half_up(y_raw)):
        raise AssertionError("Saved consensus grades differ from floor(raw_mean + 0.5)")

    # These are alternative summaries of the same repeated panel scores, not
    # alternative training samples or measures of prediction accuracy.
    mean_grade = y_grade
    median_grade = _half_up(_weighted_median(counts))
    median_values = _weighted_median(counts)
    modal_counts = counts.max(axis=-1, keepdims=True)
    mode_tied = (counts == modal_counts).sum(axis=-1) > 1
    mode_grade = counts.argmax(axis=-1).astype(np.int8)  # deterministic tie break: lowest grade
    rater_equal_mean, rater_stats = _equal_taster_means(data)
    rater_equal_grade = _half_up(rater_equal_mean)
    individual = np.broadcast_to(np.arange(7), counts.shape) * counts
    individual_scores = np.repeat(np.arange(7, dtype=np.int8), counts.sum(axis=(0, 1)))

    summary_rows = [
        _distribution_row(
            "individual_raw_ratings",
            "individual rating record; repeated records weight beers by record count",
            individual_scores,
            counts,
        ),
        _distribution_row(
            "mean_half_up",
            "one beer-attribute consensus; floor(mean+0.5)",
            mean_grade,
            counts,
            np.zeros_like(mean_grade),
        ),
        _distribution_row(
            "median_half_up",
            "one beer-attribute consensus; median then floor(median+0.5)",
            median_grade,
            counts,
            median_grade.astype(int) - mean_grade.astype(int),
            median_tie_count=int(np.sum((_weighted_median(counts) % 1) != 0)),
        ),
        _distribution_row(
            "mode_lowest_tie",
            "one beer-attribute consensus; lowest grade among tied modes",
            mode_grade,
            counts,
            mode_grade.astype(int) - mean_grade.astype(int),
            int(mode_tied.sum()),
        ),
        _distribution_row(
            "equal_taster_mean_half_up",
            "one beer-attribute consensus; repeated rows averaged within taster, then tasters equal-weighted",
            rater_equal_grade,
            counts,
            rater_equal_grade.astype(int) - mean_grade.astype(int),
        ),
    ]
    summary = pd.DataFrame(summary_rows)

    by_target = []
    for j, target in enumerate(target_names):
        for method, labels in (
            ("mean_half_up", mean_grade),
            ("median_half_up", median_grade),
            ("mode_lowest_tie", mode_grade),
            ("equal_taster_mean_half_up", rater_equal_grade),
        ):
            agreement = labels[:, j].astype(int) - mean_grade[:, j].astype(int)
            by_target.append(
                {
                    "target": target,
                    "method": method,
                    "beer_count": len(mean_grade),
                    "exact_agreement_vs_mean": float(np.mean(agreement == 0)),
                    "within1_agreement_vs_mean": float(np.mean(np.abs(agreement) <= 1)),
                    "mae_grade_vs_mean": float(np.mean(np.abs(agreement))),
                    "mean_grade": float(labels[:, j].mean()),
                    "mode_tie_beers": int(mode_tied[:, j].sum())
                    if method == "mode_lowest_tie"
                    else 0,
                    "median_half_tie_beers": int(np.sum((median_values[:, j] % 1) != 0))
                    if method == "median_half_up"
                    else 0,
                    "record_vs_equal_taster_raw_mean_mae": float(
                        np.mean(np.abs(rater_equal_mean[:, j] - y_raw[:, j]))
                    )
                    if method == "equal_taster_mean_half_up"
                    else np.nan,
                    "record_vs_equal_taster_raw_mean_max_abs": float(
                        np.max(np.abs(rater_equal_mean[:, j] - y_raw[:, j]))
                    )
                    if method == "equal_taster_mean_half_up"
                    else np.nan,
                    **{f"grade_{g}_count": int((labels[:, j] == g).sum()) for g in range(7)},
                }
            )
    target_table = pd.DataFrame(by_target)

    diagnostics = {
        "n_beers": int(y_grade.shape[0]),
        "n_targets": int(y_grade.shape[1]),
        "n_beer_target_cells": int(y_grade.size),
        "n_individual_ratings": int(counts.sum()),
        "individual_grade_counts": counts.sum(axis=(0, 1)).astype(int).tolist(),
        "individual_zero_share": float(counts[..., 0].sum() / counts.sum()),
        "modal_tie_cells": int(mode_tied.sum()),
        "median_half_tie_cells": int(np.sum((median_values % 1) != 0)),
        "median_vs_mean_consensus": {
            "exact_agreement": float(np.mean(median_grade == mean_grade)),
            "within1_agreement": float(
                np.mean(np.abs(median_grade.astype(int) - mean_grade.astype(int)) <= 1)
            ),
            "grade_mae": float(np.mean(np.abs(median_grade.astype(int) - mean_grade.astype(int)))),
        },
        "mode_vs_mean_consensus": {
            "exact_agreement": float(np.mean(mode_grade == mean_grade)),
            "within1_agreement": float(
                np.mean(np.abs(mode_grade.astype(int) - mean_grade.astype(int)) <= 1)
            ),
            "grade_mae": float(np.mean(np.abs(mode_grade.astype(int) - mean_grade.astype(int)))),
            "mode_tie_share": float(mode_tied.mean()),
        },
        "rater_equal_vs_record_weighted": {
            "mean_abs_raw_mean_difference": float(np.mean(np.abs(rater_equal_mean - y_raw))),
            "median_abs_raw_mean_difference": float(np.median(np.abs(rater_equal_mean - y_raw))),
            "p95_abs_raw_mean_difference": float(
                np.quantile(np.abs(rater_equal_mean - y_raw), 0.95)
            ),
            "p99_abs_raw_mean_difference": float(
                np.quantile(np.abs(rater_equal_mean - y_raw), 0.99)
            ),
            "max_abs_raw_mean_difference": float(np.max(np.abs(rater_equal_mean - y_raw))),
            "beer_target_cells": int(y_raw.size),
            "consensus_grade_flip_cells": int(np.sum(rater_equal_grade != mean_grade)),
            "consensus_grade_flip_rate": float(np.mean(rater_equal_grade != mean_grade)),
            "exact_grade_agreement": float(np.mean(rater_equal_grade == mean_grade)),
        },
        "rater_weighting_audit": rater_stats,
        "mean_grade_rounding": "floor(arithmetic mean of individual 0-6 ratings + 0.5); ties round upward",
        "median_grade_rounding": "discrete median; even-sample median averages the two central grades; then floor(median+0.5)",
        "mode_tie_rule": "lowest grade among tied modes",
        "estimand_note": "Individual-rating distribution weights beer-attribute pairs by rating-record count; repeated rows are not independent beers. Consensus distributions give each beer-attribute cell equal weight.",
    }
    return summary, target_table, diagnostics


def write_label_outputs(data: dict[str, np.ndarray]) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary, by_target, diagnostics = label_aggregation_sensitivity(data)
    summary.to_csv(TABLES / "q1_sensitivity_aggregation.csv", index=False, encoding="utf-8-sig")
    by_target.to_csv(
        TABLES / "q1_sensitivity_aggregation_by_target.csv", index=False, encoding="utf-8-sig"
    )
    (ARTIFACTS / "q1_sensitivity_label_audit.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_aggregation(summary)
    return diagnostics


def _plot_aggregation(summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    set_style()
    palette = ["#24557A", "#299C95", "#D9A441", "#C46A5A"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    grades = np.arange(7)
    ind = summary.loc[summary.method.eq("individual_raw_ratings")].iloc[0]
    axes[0].bar(grades, [ind[f"grade_{g}_share"] for g in grades], color=palette[0], width=0.7)
    axes[0].set_title("Individual panel ratings")
    axes[0].set_xlabel("Original rating (0–6)")
    axes[0].set_ylabel("Share")
    consensus = ["mean_half_up", "median_half_up", "mode_lowest_tie", "equal_taster_mean_half_up"]
    labels = ["Record-weighted mean", "Median", "Mode", "Equal-taster mean"]
    width = 0.18
    for i, (method, label) in enumerate(zip(consensus, labels)):
        row = summary.loc[summary.method.eq(method)].iloc[0]
        axes[1].bar(
            grades + (i - 1.5) * width,
            [row[f"grade_{g}_share"] for g in grades],
            width=width,
            color=palette[i],
            label=label,
        )
    axes[1].set_title("Consensus grades, equal beer-attribute weight")
    axes[1].set_xlabel("Consensus grade (0–6)")
    axes[1].legend(frameon=False)
    fig.suptitle("Repeated ratings and alternative beer-level consensus summaries", fontsize=13)
    savefig(fig, "fig31_grade_aggregation_sensitivity")


# 基于内层预测求解不同收缩强度下的权重。
def _weight_solution(
    inner_predictions: list[np.ndarray], y_train: np.ndarray, target_lambda: float
) -> tuple[np.ndarray, np.ndarray]:
    p = np.stack(inner_predictions, axis=-1)
    m = p.shape[-1]
    sd = np.maximum(y_train.std(axis=0), 0.05)
    errors = (p - y_train[..., None]) / sd[None, :, None]
    cov = np.einsum("ntm,ntk->mk", errors, errors) / (errors.shape[0] * errors.shape[1])
    prior = np.ones(m) / m
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
    global_result = minimize(
        lambda w: float(w @ cov @ w + GLOBAL_LAMBDA * np.sum((w - prior) ** 2)),
        prior,
        method="SLSQP",
        bounds=[(0, 1)] * m,
        constraints=cons,
        options={"ftol": 1e-10},
    )
    global_weights = global_result.x if global_result.success else prior
    weights = []
    for j in range(y_train.shape[1]):
        e = errors[:, j, :]
        c = e.T @ e / len(e)
        result = minimize(
            lambda w: float(w @ c @ w + target_lambda * np.sum((w - global_weights) ** 2)),
            global_weights,
            method="SLSQP",
            bounds=[(0, 1)] * m,
            constraints=cons,
            options={"ftol": 1e-9},
        )
        weights.append(result.x if result.success else global_weights)
    return np.asarray(weights), np.asarray(global_weights)


def _grade_metrics_by_target(y_grade: np.ndarray, y_pred_raw: np.ndarray) -> list[dict]:
    pred_grade = _half_up(y_pred_raw)
    rows = []
    for j, target in enumerate(load_data()["target_names"].astype(str)):
        truth, pred = y_grade[:, j].astype(int), pred_grade[:, j].astype(int)
        union = np.unique(np.r_[truth, pred])
        qwk = (
            float(cohen_kappa_score(truth, pred, labels=list(range(7)), weights="quadratic"))
            if len(union) > 1
            else np.nan
        )
        rows.append(
            {
                "target": target,
                "grade_accuracy": float(np.mean(truth == pred)),
                "grade_within1": float(np.mean(np.abs(truth - pred) <= 1)),
                "grade_mae": float(np.mean(np.abs(truth - pred))),
                "qwk": qwk,
                "qwk_defined": bool(len(union) > 1),
            }
        )
    return rows


def _load_q1_runtime():
    """Import Q1 under its canonical module name, used by the saved joblib objects."""
    return importlib.import_module("q1")


# 沿用对应外层划分比较权重收缩参数的影响。
def lambda_sensitivity(data: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    q1 = _load_q1_runtime()
    families = list(q1.FAMILY_NAMES)
    y = np.column_stack([data["y_z"], data["y_raw"]]).astype(float)
    y_grade = data["y_grade"].astype(int)
    x = data["X_raw"].astype(float)
    splits = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    fold_rows, target_rows = [], []
    completed_folds, missing = [], []
    oof_by_lambda = {lam: np.full_like(y, np.nan, dtype=float) for lam in LAMBDAS}
    weight_diffs, prediction_diffs, family_prediction_diffs = {}, {}, {}

    for fold in range(3):
        model_path = ARTIFACTS / f"q1_outer{fold}.joblib"
        if not model_path.is_file():
            missing.append(str(model_path))
            continue
        predictor = joblib.load(model_path)
        train = splits[f"train_{fold}"].astype(int)
        test = splits[f"test_{fold}"].astype(int)
        if [m.family for m in predictor.models] != families:
            raise AssertionError(
                f"Saved outer{fold} model families differ from preregistered family order"
            )

        inner_preds = []
        for family, model in zip(families, predictor.models):
            options = q1.FAMILIES[family]
            matches = [i for i, p in enumerate(options) if p == model.params]
            if len(matches) != 1:
                raise ValueError(
                    f"Cannot uniquely identify selected cache for outer{fold}/{family}: {model.params}"
                )
            cache = ARTIFACTS / "q1_cache" / f"outer{fold}_{family}_{matches[0]}.npz"
            if not cache.is_file():
                missing.append(str(cache))
                inner_preds = []
                break
            with np.load(cache, allow_pickle=False) as stored:
                pred = stored["pred"]
            if pred.shape != (len(train), y.shape[1]):
                raise ValueError(
                    f"Unexpected selected-family inner OOF shape for {cache}: {pred.shape}"
                )
            inner_preds.append(pred)
        if not inner_preds:
            continue

        # Base estimators are already fit on this outer training fold. This is
        # prediction only; no hyperparameters or model objects are refit here.
        p_test = np.stack([model.predict(x[test]) for model in predictor.models], axis=-1)
        if p_test.shape != (len(test), y.shape[1], len(families)):
            raise ValueError(f"Unexpected outer{fold} family test-prediction shape: {p_test.shape}")
        saved_q1_main = np.einsum("ntm,tm->nt", p_test, predictor.weights)
        test_weight_diff = np.nan
        test_prediction_diff = np.nan
        per_family_diff = np.full(len(families), np.nan)

        q1_oof_path = ARTIFACTS / "q1_outer_predictions.npz"
        if q1_oof_path.is_file():
            with np.load(q1_oof_path, allow_pickle=False) as q1_oof:
                for j, family in enumerate(families):
                    per_family_diff[j] = np.max(np.abs(p_test[:, :, j] - q1_oof[family][test]))
                test_prediction_diff = float(
                    np.max(np.abs(saved_q1_main - q1_oof["Adaptive_ensemble"][test]))
                )
        family_prediction_diffs[fold] = {
            family: float(per_family_diff[j]) for j, family in enumerate(families)
        }

        for lam in LAMBDAS:
            weights, global_weights = _weight_solution(inner_preds, y[train], lam)
            pred = np.einsum("ntm,tm->nt", p_test, weights)
            oof_by_lambda[lam][test] = pred
            weight_diff = (
                float(np.max(np.abs(weights - predictor.weights))) if lam == 0.15 else np.nan
            )
            prediction_diff = float(np.max(np.abs(pred - saved_q1_main))) if lam == 0.15 else np.nan
            if lam == 0.15:
                weight_diffs[fold] = weight_diff
                prediction_diffs[fold] = (
                    prediction_diff if np.isnan(test_prediction_diff) else test_prediction_diff
                )
            fold_raw = _hierarchy_project(pred[:, 50:])
            gm = grade_metrics(y[test, 50:], fold_raw)
            fold_rows.append(
                {
                    "fold": fold,
                    "lambda_target": lam,
                    "n_test_beers": len(test),
                    "z_macro_r2": float(
                        r2_score(y[test, :50], pred[:, :50], multioutput="uniform_average")
                    ),
                    "z_macro_mae": float(mean_absolute_error(y[test, :50], pred[:, :50])),
                    "raw_mean_mae": float(mean_absolute_error(y[test, 50:], fold_raw)),
                    "grade_accuracy": gm["grade_accuracy"],
                    "grade_within1": gm["grade_within1"],
                    "grade_mae": gm["grade_mae"],
                    "qwk_macro": gm["qwk_macro"],
                    "max_weight_diff_vs_q1_main_at_0.15": weight_diff,
                    "max_prediction_diff_vs_q1_main_at_0.15": prediction_diff,
                    "max_outer_family_prediction_diff_vs_saved_q1_oof": float(
                        np.nanmax(per_family_diff)
                    )
                    if np.isfinite(per_family_diff).any()
                    else np.nan,
                }
            )
        completed_folds.append(fold)

    for lam in LAMBDAS:
        if len(completed_folds) > 1:
            completed_rows = np.concatenate(
                [splits[f"test_{k}"].astype(int) for k in completed_folds]
            )
            pred = oof_by_lambda[lam][completed_rows]
            truth = y[completed_rows]
            raw = _hierarchy_project(pred[:, 50:])
            gm = grade_metrics(truth[:, 50:], raw)
            fold_rows.append(
                {
                    "fold": "OOF_all"
                    if len(completed_folds) == 3
                    else "OOF_partial_" + "-".join(map(str, completed_folds)),
                    "lambda_target": lam,
                    "n_test_beers": len(completed_rows),
                    "z_macro_r2": float(
                        r2_score(truth[:, :50], pred[:, :50], multioutput="uniform_average")
                    ),
                    "z_macro_mae": float(mean_absolute_error(truth[:, :50], pred[:, :50])),
                    "raw_mean_mae": float(mean_absolute_error(truth[:, 50:], raw)),
                    "grade_accuracy": gm["grade_accuracy"],
                    "grade_within1": gm["grade_within1"],
                    "grade_mae": gm["grade_mae"],
                    "qwk_macro": gm["qwk_macro"],
                    "max_weight_diff_vs_q1_main_at_0.15": np.nan,
                    "max_prediction_diff_vs_q1_main_at_0.15": np.nan,
                    "max_outer_family_prediction_diff_vs_saved_q1_oof": np.nan,
                }
            )
        if len(completed_folds) == 3:
            pred = oof_by_lambda[lam]
            raw = _hierarchy_project(pred[:, 50:])
            for j, target in enumerate(data["target_names"].astype(str)):
                truth_z = y[:, j]
                truth_raw = y[:, 50 + j]
                pred_raw = raw[:, j]
                pred_grade = _half_up(pred_raw)
                y_g = y_grade[:, j]
                union = np.unique(np.r_[y_g, pred_grade])
                target_rows.append(
                    {
                        "target": target,
                        "lambda_target": lam,
                        "z_r2_oof": float(r2_score(truth_z, pred[:, j])),
                        "z_mae_oof": float(mean_absolute_error(truth_z, pred[:, j])),
                        "raw_mean_mae_oof": float(mean_absolute_error(truth_raw, pred_raw)),
                        "grade_accuracy_oof": float(np.mean(y_g == pred_grade)),
                        "grade_within1_oof": float(np.mean(np.abs(y_g - pred_grade) <= 1)),
                        "grade_mae_oof": float(np.mean(np.abs(y_g - pred_grade))),
                        "qwk_oof": float(
                            cohen_kappa_score(
                                y_g, pred_grade, labels=list(range(7)), weights="quadratic"
                            )
                        )
                        if len(union) > 1
                        else np.nan,
                    }
                )

    status = (
        "complete"
        if len(completed_folds) == 3
        else ("partial" if completed_folds else "waiting_for_outer_models")
    )
    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(target_rows),
        {
            "status": status,
            "lambda_values": list(LAMBDAS),
            "global_lambda_fixed": GLOBAL_LAMBDA,
            "families": families,
            "completed_outer_folds": completed_folds,
            "missing_files": missing,
            "weight_max_abs_diff_at_0.15_by_fold": weight_diffs,
            "prediction_max_abs_diff_at_0.15_by_fold": prediction_diffs,
            "family_prediction_max_abs_diff_vs_q1_oof_by_fold": family_prediction_diffs,
            "scope": "fixed selected base models and selected-family inner OOF predictions; no refit",
        },
    )


def _hierarchy_project(raw: np.ndarray) -> np.ndarray:
    out = np.clip(np.asarray(raw, dtype=float), 0, 6).copy()
    for start in (0, 5, 10, 15, 20, 25):
        out[:, start + 1 : start + 5] = np.minimum(
            out[:, start + 1 : start + 5], out[:, start, None]
        )
    return out


# 核对样本划分与预测来源。
def audit_q1_sources(data: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    splits = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    assignment = np.full(len(data["beers"]), -1, dtype=int)
    split_pass = True
    for fold in range(3):
        train, test = splits[f"train_{fold}"], splits[f"test_{fold}"]
        split_pass &= len(set(train.tolist()).intersection(test.tolist())) == 0
        split_pass &= not np.any(assignment[test] != -1)
        assignment[test] = fold
    split_pass &= np.all(assignment >= 0) and len(np.unique(data["beers"])) == len(data["beers"])
    rows.append(
        {
            "check": "beer-level outer split",
            "status": "PASS" if split_pass else "FAIL",
            "evidence": "250 unique beers; saved 3 outer test masks are disjoint and cover each beer once",
        }
    )

    grade_pass = np.array_equal(data["y_grade"], _half_up(data["y_raw"]))
    rows.append(
        {
            "check": "consensus-grade rounding",
            "status": "PASS" if grade_pass else "FAIL",
            "evidence": "y_grade equals floor(y_raw + 0.5) for every beer-target cell",
        }
    )
    mapping = pd.read_csv(TABLES / "raw_beer_mapping.csv")
    reconciled = pd.read_csv(TABLES / "raw_z_reconciliation.csv")
    unique_pass = (
        len(mapping) == 250
        and mapping.unique_match_count.eq(1).all()
        and reconciled.reproduced_within_tolerance.sum() == 38
    )
    rows.append(
        {
            "check": "raw panel fingerprint",
            "status": "PASS" if unique_pass else "FAIL",
            "evidence": "250 one-to-one beer matches from 38 reproducible targets; 12 z-score target differences remain explicitly unresolved",
        }
    )

    label_audit = json.loads(
        (ARTIFACTS / "q1_sensitivity_label_audit.json").read_text(encoding="utf-8")
    )
    rater_equal = label_audit["rater_equal_vs_record_weighted"]
    rows.append(
        {
            "check": "rating-record vs equal-taster weighting",
            "status": "PASS",
            "evidence": f"Repeated records were averaged within beer×taster before equal-taster aggregation; continuous mean MAE={rater_equal['mean_abs_raw_mean_difference']:.6f}; consensus grade flips={rater_equal['consensus_grade_flip_cells']}/{rater_equal['beer_target_cells']} ({rater_equal['consensus_grade_flip_rate']:.3%}). Main record-weighted definition is unchanged.",
        }
    )

    q1_source = (PROJECT_ROOT / "solution" / "q1.py").read_text(encoding="utf-8")
    compact_q1 = re.sub(r"\s+", "", q1_source)
    spans = {
        node.name: f"{node.lineno}-{node.end_lineno}"
        for node in ast.parse(q1_source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    fold_safe = (
        "Candidate(name,params,SEED+k).fit(X[tr],Y[tr])" in compact_q1
        and 'builder=FeatureBuilder(self.family=="CatBoost_network").fit(X)' in compact_q1
        and 'nested_fit(X[tr],Y[tr],f"outer{k}")' in compact_q1
        and "predictor.models[j].predict(X[te])" in compact_q1
    )
    rows.append(
        {
            "check": "Q1 preprocessing/selection leakage source review",
            "status": "PASS" if fold_safe else "REVIEW",
            "evidence": f"Candidate feature builder fits on the supplied fold; inner candidates fit only X[tr]/Y[tr]; outer nested_fit receives outer-train rows; test predictions use X[te] (q1.py Candidate:{spans['Candidate']}, nested_fit:{spans['nested_fit']}, run:{spans['run']}). Static source check, not runtime proof.",
        }
    )

    origin_grouped = 'row.get("origin","unknown")' in compact_q1
    rows.append(
        {
            "check": "chemical-origin threshold prior grouping",
            "status": "PASS" if origin_grouped else "REVIEW",
            "evidence": f"Threshold-prior groups use the feature dictionary origin field rather than file-provenance source (q1.py FeatureBuilder:{spans['FeatureBuilder']}).",
        }
    )

    common_source = (PROJECT_ROOT / "solution" / "common.py").read_text(encoding="utf-8")
    qwk_rule = "len(np.unique(np.r_[truth[:,k],grade[:,k]]))>1" in re.sub(r"\s+", "", common_source)
    metric_span = next(
        f"{n.lineno}-{n.end_lineno}"
        for n in ast.parse(common_source).body
        if isinstance(n, ast.FunctionDef) and n.name == "grade_metrics"
    )
    rows.append(
        {
            "check": "ordinal metric constant-dimension rule",
            "status": "PASS" if qwk_rule else "REVIEW",
            "evidence": f"grade_accuracy/within1/grade_MAE count every beer-target cell; quadratic kappa excludes a target only when truth and prediction together contain one class (common.py grade_metrics:{metric_span}).",
        }
    )
    return pd.DataFrame(rows)


def _summary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "macro_r2": float(r2_score(y, pred, multioutput="uniform_average")),
        "macro_mae": float(mean_absolute_error(y, pred)),
        "macro_rmse": float(np.sqrt(np.mean((y - pred) ** 2, axis=0)).mean()),
    }


# 用相同标签和预测范围比较强基线并汇总不确定性。
def strong_baseline_comparison(
    data: dict[str, np.ndarray], bootstrap_replicates: int = 1000
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    main_path = ARTIFACTS / "q1_outer_predictions.npz"
    author_path = ARTIFACTS / "q1_author_benchmark.npz"
    if not main_path.is_file() or not author_path.is_file():
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            {
                "status": "waiting_for_oof_predictions",
                "missing": [str(p) for p in (main_path, author_path) if not p.is_file()],
            },
        )
    main_file = np.load(main_path, allow_pickle=False)
    author_file = np.load(author_path, allow_pickle=False)
    target_names = data["target_names"].astype(str)
    y = data["y_z"].astype(float)
    main = main_file["Adaptive_ensemble"][:, :50].astype(float)
    author = author_file["oof_pred"].astype(float)
    if main.shape != y.shape or author.shape != y.shape:
        raise ValueError(
            f"Same-task OOF shapes required: y={y.shape}, main={main.shape}, author={author.shape}"
        )
    if not np.array_equal(main_file["truth"][:, :50], y) or not np.array_equal(
        author_file["oof_true"], y
    ):
        raise AssertionError(
            "At least one OOF artifact does not use the canonical attachment-4 labels"
        )
    splits = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    expected_fold = np.full(len(y), -1, dtype=np.int8)
    for fold in range(3):
        test = splits[f"test_{fold}"].astype(int)
        if np.any(expected_fold[test] != -1):
            raise AssertionError("Outer test masks overlap")
        expected_fold[test] = fold
    if not np.array_equal(main_file["fold"], expected_fold) or not np.array_equal(
        author_file["outer_fold_by_row"], expected_fold
    ):
        raise AssertionError(
            "Q1 and author-family predictions do not share the exact outer test masks"
        )

    overall_rows = []
    for name, pred in (("Adaptive_ensemble", main), ("Author_GBR_reduced_search", author)):
        overall_rows.append(
            {"model": name, "n_beers": len(y), "n_targets": y.shape[1], **_summary_metrics(y, pred)}
        )
    main_metrics, author_metrics = overall_rows
    metric_deltas = {
        k: (main_metrics[k] - author_metrics[k]) for k in ("macro_r2", "macro_mae", "macro_rmse")
    }
    by_target = []
    for j, target in enumerate(target_names):
        r2_main = float(r2_score(y[:, j], main[:, j]))
        r2_author = float(r2_score(y[:, j], author[:, j]))
        mae_main = float(mean_absolute_error(y[:, j], main[:, j]))
        mae_author = float(mean_absolute_error(y[:, j], author[:, j]))
        rmse_main = float(np.sqrt(np.mean((y[:, j] - main[:, j]) ** 2)))
        rmse_author = float(np.sqrt(np.mean((y[:, j] - author[:, j]) ** 2)))
        by_target.append(
            {
                "target": target,
                "main_r2": r2_main,
                "author_gbr_r2": r2_author,
                "delta_r2_main_minus_author": r2_main - r2_author,
                "main_mae": mae_main,
                "author_gbr_mae": mae_author,
                "mae_reduction_author_minus_main": mae_author - mae_main,
                "main_rmse": rmse_main,
                "author_gbr_rmse": rmse_author,
                "rmse_reduction_author_minus_main": rmse_author - rmse_main,
            }
        )
    by_target_frame = pd.DataFrame(by_target)

    # Paired, style-stratified resampling of fixed cross-fitted predictions.
    # This estimates conditional metric variability on these folds, not training-algorithm uncertainty.
    styles = np.asarray(data["styles"]).astype(str)
    style_rows = {s: np.flatnonzero(styles == s) for s in np.unique(styles)}
    rng = np.random.default_rng(20261027)
    draws = []
    for b in range(bootstrap_replicates):
        idx = np.concatenate(
            [rng.choice(rows, size=len(rows), replace=True) for rows in style_rows.values()]
        )
        m = _summary_metrics(y[idx], main[idx])
        a = _summary_metrics(y[idx], author[idx])
        draws.append(
            {
                "replicate": b,
                "delta_r2_main_minus_author": m["macro_r2"] - a["macro_r2"],
                "mae_reduction_author_minus_main": a["macro_mae"] - m["macro_mae"],
                "rmse_reduction_author_minus_main": a["macro_rmse"] - m["macro_rmse"],
            }
        )
    draws_frame = pd.DataFrame(draws)
    intervals = {
        col: [
            float(draws_frame[col].quantile(0.025)),
            float(draws_frame[col].quantile(0.5)),
            float(draws_frame[col].quantile(0.975)),
        ]
        for col in draws_frame.columns
        if col != "replicate"
    }
    result = {
        "status": "complete",
        "comparison": "paired same-beer, same-target outer OOF on attachment-4 standardized sensory scores",
        "models": overall_rows,
        "point_differences_main_minus_author": metric_deltas,
        "interpretation_sign": {
            "macro_r2": "positive favors main",
            "macro_mae": "negative favors main",
            "macro_rmse": "negative favors main",
        },
        "style_stratified_paired_bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": 20261027,
            "strata": "official fine styles",
            "percentile_2_5_median_97_5": intervals,
            "scope": "conditional on fixed OOF predictions and these outer splits; not a confidence interval for refitting the training algorithm",
        },
        "same_outer_masks": True,
        "same_labels": True,
        "n_beers": len(y),
        "n_targets": y.shape[1],
        "note": "The author GBR comparator is a four-configuration reduced search within the documented parameter family, not the full paper grid; no 0-6 grade comparison is made because this baseline was trained on y_z only.",
    }
    return by_target_frame, draws_frame, result


def write_methods_note(
    label_diagnostics: dict,
    audit: pd.DataFrame,
    lambda_results: dict | None = None,
    strong_results: dict | None = None,
) -> None:
    med = label_diagnostics["median_vs_mean_consensus"]
    mode = label_diagnostics["mode_vs_mean_consensus"]
    equal = label_diagnostics["rater_equal_vs_record_weighted"]
    rater = label_diagnostics["rater_weighting_audit"]
    lines = [
        "# Q1标签与权重敏感性审查",
        "",
        "## 标签汇总口径",
        "",
        f"公开原始面板为{label_diagnostics['n_individual_ratings']:,}条0–6评分，来自{label_diagnostics['n_beers']}款啤酒和{label_diagnostics['n_targets']}个属性。主共识等级以啤酒-属性为单位，将每条品评记录等权平均后按floor(mean+0.5)半分向上取整。记录数不等于独立评分员数：原始数据包含同一啤酒-评分员的重复记录，也有12款酒跨日期品评。中位数敏感性使用离散原始评分的样本中位数，偶数条时取两中央等级均值后再半分向上取整；众数并列时取最低等级。另比较先在啤酒×评分员内平均重复记录、再对评分员等权的方案，主定义保持记录等权不变。原始评分分布按评分记录加权，啤酒级共识分布每个啤酒-属性格权重相同，估计对象不同。详见`tables/q1_sensitivity_aggregation.csv`和`tables/q1_sensitivity_aggregation_by_target.csv`。",
        f"原始文件有{rater['raw_rows']:,}条记录、{rater['unique_tasters']}名评分员；每款啤酒记录数3–31（中位数8），独立评分员数3–14（中位数8），{rater['beer_taster_pairs_with_multiple_records']}个啤酒×评分员组合包含重复记录，{rater['beers_with_multiple_dates']}款酒跨日期。记录等权均值与先组合内平均、再评分员等权均值的连续绝对差平均{equal['mean_abs_raw_mean_difference']:.4f}、最大{equal['max_abs_raw_mean_difference']:.4f}；两种均值四舍五入后的共识等级仅{equal['consensus_grade_flip_cells']}/{equal['beer_target_cells']}格翻转（{equal['consensus_grade_flip_rate']:.3%}）。因此保留记录等权为主定义，另作敏感性对照，不把记录数当作独立评分员数。",
        f"相对均值共识，半分向上取整的中位数标签精确一致率{med['exact_agreement']:.2%}、±1一致率{med['within1_agreement']:.2%}；最低等级破并列众数精确一致率{mode['exact_agreement']:.2%}、±1一致率{mode['within1_agreement']:.2%}。众数并列出现在{label_diagnostics['modal_tie_cells']}/{label_diagnostics['n_beer_target_cells']}个啤酒-属性格；结论对共识统计量定义敏感，故不以中位数/众数替代已冻结的均值标签。",
        "",
        "## Q1嵌套验证审查",
        "",
        "外层划分以250款啤酒为粒度，保存的3个测试掩码互斥且各覆盖一次。源码审阅显示每个候选的填补/标准化/特征构造在其训练折拟合，内层OOF只用于选参与权重学习，外层测试只作预测；这支持无明显外层标签泄漏的结论，但属于源码与产物核验，不等同于形式化证明。匿名原始评分映射通过38维唯一指纹核对，另12维差异保持未确认，不影响Q1对附件4全部50个目标的训练。QWK仅在真值与预测合并后至少含两个等级的目标上计算；准确率、±1比例和等级MAE按全部啤酒-目标单元汇总。审计表：`tables/q1_sensitivity_audit.csv`。",
        "",
        "## 固定基模型的权重正则敏感性",
        "",
    ]
    if lambda_results and lambda_results.get("status") == "complete":
        lines.append(
            "只改变每目标权重向全局权重收缩的λ，其他正则项固定为0.015，底层模型、超参数、折内OOF和外层测试预测全部复用。λ=.15为预登记主值；与原始Q1权重/OOF预测的最大差异见`tables/q1_sensitivity_lambda.csv`，不根据外层结果重新选择主λ。敏感性结果分外层折、全体OOF和目标维度保存于`tables/q1_sensitivity_lambda.csv`及`tables/q1_sensitivity_lambda_by_target.csv`。"
        )
    elif lambda_results and lambda_results.get("status") == "partial":
        lines.append(
            f"已完成外层折{lambda_results.get('completed_outer_folds')}的权重敏感性，继续复用底层模型和已选家族内层OOF；尚未到达的外层模型列于状态文件。λ=.15保持主值，不因已完成折的结果改参。"
        )
    else:
        lines.append(
            "正在等待Q1外层模型、已选家族的内层OOF缓存和外层预测文件；拿齐后只变更目标权重收缩λ，不重新训练基础模型。"
        )
    lines.extend(["", "## 与作者GBR算法族基线的公平比较", ""])
    if strong_results and strong_results.get("status") == "complete":
        m, a = strong_results["models"]
        delta = strong_results["point_differences_main_minus_author"]
        lines.append(
            f"主集成与作者GBR缩减搜索在相同的250款啤酒、50个附件4标准化目标、外层测试mask上逐样本配对。宏R²分别为{m['macro_r2']:.4f}与{a['macro_r2']:.4f}（差{delta['macro_r2']:+.4f}），宏MAE分别为{m['macro_mae']:.4f}与{a['macro_mae']:.4f}，宏RMSE分别为{m['macro_rmse']:.4f}与{a['macro_rmse']:.4f}。按正式细分类别分层、对固定OOF预测进行1000次配对bootstrap得到条件指标的百分位区间；它不表示重新训练算法的置信区间。详细JSON及逐目标差值分别见`artifacts/q1_strong_comparison.json`和`tables/q1_strong_comparison_by_target.csv`。"
        )
    else:
        lines.append(
            "等待主Q1外层OOF预测后，按同啤酒、同目标和同一外层测试mask，与作者GBR缩减搜索做配对比较；按风格重采样的区间仅描述固定OOF预测的条件不确定性。"
        )
    lines.extend(
        [
            "",
            "## 标签分布图",
            "",
            "`figures/fig31_grade_aggregation_sensitivity`分别展示重复面板评分与四种啤酒级共识等级分布；图题区分了加权单位。",
            "",
        ]
    )
    (PROJECT_ROOT / "solution" / "paper" / "q1_sensitivity.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="write aggregation sensitivity without waiting for Q1 outer artifacts",
    )
    args = parser.parse_args()
    data = load_data()
    label_diagnostics = write_label_outputs(data)
    audit = audit_q1_sources(data)
    audit.to_csv(TABLES / "q1_sensitivity_audit.csv", index=False, encoding="utf-8-sig")
    if args.labels_only:
        write_methods_note(label_diagnostics, audit)
        print(
            json.dumps({"status": "labels_only", **label_diagnostics}, ensure_ascii=False, indent=2)
        )
        return
    summary, targets, lambda_status = lambda_sensitivity(data)
    if lambda_status.get("status") in {"complete", "partial"}:
        summary.to_csv(TABLES / "q1_sensitivity_lambda.csv", index=False, encoding="utf-8-sig")
    if lambda_status.get("status") == "complete":
        targets.to_csv(
            TABLES / "q1_sensitivity_lambda_by_target.csv", index=False, encoding="utf-8-sig"
        )
    (ARTIFACTS / "q1_sensitivity_lambda_status.json").write_text(
        json.dumps(lambda_status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    target_comparison, bootstrap_draws, strong_status = strong_baseline_comparison(data)
    if strong_status.get("status") == "complete":
        target_comparison.to_csv(
            TABLES / "q1_strong_comparison_by_target.csv", index=False, encoding="utf-8-sig"
        )
        bootstrap_draws.to_csv(
            TABLES / "q1_strong_comparison_bootstrap.csv", index=False, encoding="utf-8-sig"
        )
    (ARTIFACTS / "q1_strong_comparison.json").write_text(
        json.dumps(strong_status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_methods_note(label_diagnostics, audit, lambda_status, strong_status)
    print(
        json.dumps(
            {
                "label_audit": label_diagnostics,
                "lambda_status": lambda_status,
                "strong_comparison": strong_status,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
