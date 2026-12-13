
"""Bounded, nested baseline from the authors' GradientBoostingRegressor family.

Run from the project root with ``.venv/Scripts/python.exe solution/benchmark.py``.
This is a preregistered reduced search, not a reproduction of the authors' full grid.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from data import ARTIFACTS, ROOT, load_data

SEED = 20261027
N_OUTER = 3
N_INNER = 3
N_JOBS = 4

# Each setting lies within values used by the authors' GridSearchCV. This
# four-point balanced subset covers both documented depths, rates, subsamples,
# and losses while fixing n_estimators at the authors' smallest grid value.
CONFIGS = [
    {
        "config_id": "GBR_SQ_D6_LR004_SUB04",
        "loss": "squared_error",
        "max_depth": 6,
        "n_estimators": 200,
        "learning_rate": 0.04,
        "subsample": 0.4,
    },
    {
        "config_id": "GBR_ABS_D6_LR008_SUB08",
        "loss": "absolute_error",
        "max_depth": 6,
        "n_estimators": 200,
        "learning_rate": 0.08,
        "subsample": 0.8,
    },
    {
        "config_id": "GBR_SQ_D9_LR004_SUB08",
        "loss": "squared_error",
        "max_depth": 9,
        "n_estimators": 200,
        "learning_rate": 0.04,
        "subsample": 0.8,
    },
    {
        "config_id": "GBR_ABS_D9_LR008_SUB04",
        "loss": "absolute_error",
        "max_depth": 9,
        "n_estimators": 200,
        "learning_rate": 0.08,
        "subsample": 0.4,
    },
]


# 缺失值填补和缩放仅在当前训练折拟合。
def _prepare_fit(x_train: np.ndarray, x_valid: np.ndarray):
    """Fit both preprocessing steps on the current training fold only."""
    imputer = SimpleImputer(strategy="mean")
    xtr = imputer.fit_transform(x_train)
    xva = imputer.transform(x_valid)
    scaler = StandardScaler()
    return scaler.fit_transform(xtr), scaler.transform(xva)


# 根据指定配置构造梯度提升回归器。
def _new_model(config: dict) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        loss=config["loss"],
        learning_rate=config["learning_rate"],
        n_estimators=config["n_estimators"],
        subsample=config["subsample"],
        min_samples_leaf=1,
        max_depth=config["max_depth"],
        max_features=None,
        random_state=0,
    )


# 逐目标进行参数选择与折外预测。
def _one_target(
    target_index: int, x: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
):
    target = target_index
    prediction = np.full(len(y), np.nan, dtype=float)
    selected_by_row = np.full(len(y), -1, dtype=np.int16)
    outer_fold_by_row = np.full(len(y), -1, dtype=np.int8)
    inner_rows, outer_rows = [], []

    with threadpool_limits(limits=1):
        for outer_i, (outer_train, outer_test) in enumerate(folds):
            x_outer, y_outer = x[outer_train], y[outer_train, target]
            # Some official fine styles have only 3 beers overall, leaving 2 in
            # an outer training split. The inner 3-fold is therefore KFold,
            # still at the beer grain, with its seed recorded below.
            inner_seed = SEED + 100 + outer_i
            inner = KFold(n_splits=N_INNER, shuffle=True, random_state=inner_seed)
            inner_splits = list(inner.split(outer_train))
            scores = np.zeros((len(CONFIGS), N_INNER), dtype=float)

            # Reuse fold-fitted feature matrices across configurations/targets;
            # each transform is fit only on its respective inner training fold.
            prepared_inner = []
            for inner_train_local, inner_valid_local in inner_splits:
                inner_train = outer_train[inner_train_local]
                inner_valid = outer_train[inner_valid_local]
                xtr, xva = _prepare_fit(x[inner_train], x[inner_valid])
                prepared_inner.append((inner_train, inner_valid, xtr, xva))

            for config_i, config in enumerate(CONFIGS):
                for inner_i, (inner_train, inner_valid, xtr, xva) in enumerate(prepared_inner):
                    model = _new_model(config)
                    model.fit(xtr, y[inner_train, target])
                    pred = model.predict(xva)
                    scores[config_i, inner_i] = r2_score(y[inner_valid, target], pred)

            means = scores.mean(axis=1)
            best_i = int(np.argmax(means))  # stable tie-break: first preregistered config
            for config_i, config in enumerate(CONFIGS):
                inner_rows.append(
                    {
                        "target": str(target),
                        "outer_fold": outer_i,
                        **config,
                        "inner_r2_mean": float(means[config_i]),
                        "inner_r2_sd": float(scores[config_i].std(ddof=1)),
                        **{
                            f"inner_r2_fold_{fold_i}": float(scores[config_i, fold_i])
                            for fold_i in range(N_INNER)
                        },
                        "selected_in_outer_fold": bool(config_i == best_i),
                        "inner_folds": N_INNER,
                        "inner_split": "KFold(shuffle=True); beer-level, nonstratified because rare styles leave <3 outer-train cases",
                    }
                )

            xtr, xte = _prepare_fit(x_outer, x[outer_test])
            best = CONFIGS[best_i]
            final = _new_model(best)
            final.fit(xtr, y_outer)
            test_prediction = final.predict(xte)
            prediction[outer_test] = test_prediction
            selected_by_row[outer_test] = best_i
            outer_fold_by_row[outer_test] = outer_i
            outer_rows.append(
                {
                    "target": str(target),
                    "outer_fold": outer_i,
                    **best,
                    "selected_inner_mean_r2": float(means[best_i]),
                    "n_train": int(len(outer_train)),
                    "n_test": int(len(outer_test)),
                    "test_r2": float(r2_score(y[outer_test, target], test_prediction)),
                    "test_rmse": float(
                        np.sqrt(mean_squared_error(y[outer_test, target], test_prediction))
                    ),
                    "test_mae": float(mean_absolute_error(y[outer_test, target], test_prediction)),
                    "split_seed": SEED,
                    "inner_seed": inner_seed,
                }
            )

    return target_index, prediction, selected_by_row, outer_fold_by_row, inner_rows, outer_rows


# 组织目标级计算并汇总基线结果。
def main() -> None:
    started = time.perf_counter()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tables = ROOT / "solution" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    log_path = ARTIFACTS / "q1_author_benchmark.log"
    data = load_data()
    x = np.asarray(data["X_raw"], dtype=float)
    y = np.asarray(data["y_z"], dtype=float)
    targets = data["target_names"].astype(str)
    beers = np.asarray(data["beers"], dtype=np.int64)
    split_file = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    folds = [
        (split_file[f"train_{i}"].astype(int), split_file[f"test_{i}"].astype(int))
        for i in range(N_OUTER)
    ]
    if x.shape != (250, 231) or y.shape != (250, 50) or len(targets) != 50:
        raise ValueError(
            f"Unexpected data contract shapes: X={x.shape}; y={y.shape}; targets={len(targets)}"
        )

    config_frame = pd.DataFrame(CONFIGS)
    config_frame["algorithm"] = "sklearn.ensemble.GradientBoostingRegressor"
    config_frame["min_samples_leaf"] = 1
    config_frame["max_features"] = "None (all features)"
    config_frame["random_state"] = 0
    config_frame["preprocessing"] = (
        "SimpleImputer(mean) + StandardScaler; each fit uses only that fold's training rows"
    )
    config_frame["selection_metric"] = "mean inner-fold R2, optimized per target per outer fold"
    config_frame["outer_reporting"] = (
        "3-fold outer OOF predictions on official 4.csv standardized labels"
    )
    config_frame["source_parameter_family"] = (
        "authors' documented GridSearchCV values; reduced preregistered subset"
    )
    config_frame["search_limit"] = (
        "n_estimators fixed at 200 (lowest source value); four configs, not full source grid"
    )
    config_frame.to_csv(tables / "q1_author_family_configs.csv", index=False, encoding="utf-8-sig")

    with log_path.open("w", encoding="utf-8") as log:
        log.write("Author GBR-family nested benchmark started\n")
        log.write(
            f"outer_seed={SEED}; outer=3; inner=3; configs={len(CONFIGS)}; targets={len(targets)}; workers={N_JOBS}\n"
        )
        log.flush()
        print(
            f"Starting {len(targets)} targets, {N_OUTER} outer folds, {N_INNER} inner folds, {len(CONFIGS)} configs, {N_JOBS} workers",
            flush=True,
        )
        predictions = np.full_like(y, np.nan, dtype=float)
        selected = np.full(y.shape, -1, dtype=np.int16)
        outer_fold_by_row = np.full(250, -1, dtype=np.int8)
        inner_all, outer_all = [], []

        results = Parallel(
            n_jobs=N_JOBS, backend="loky", return_as="generator_unordered", verbose=0
        )(delayed(_one_target)(j, x, y, folds) for j in range(y.shape[1]))
        for done, result in enumerate(results, start=1):
            j, pred, best_by_row, fold_by_row, inner_rows, outer_rows = result
            predictions[:, j] = pred
            selected[:, j] = best_by_row
            if np.any(outer_fold_by_row >= 0) and not np.array_equal(
                outer_fold_by_row, fold_by_row
            ):
                raise ValueError("Outer fold assignment differs between targets")
            outer_fold_by_row = fold_by_row
            inner_all.extend(inner_rows)
            outer_all.extend(outer_rows)
            message = f"{done}/{y.shape[1]} targets complete: {targets[j]} ({time.perf_counter() - started:.1f}s)"
            print(message, flush=True)
            log.write(message + "\n")
            log.flush()

    if not np.isfinite(predictions).all() or np.any(selected < 0) or np.any(outer_fold_by_row < 0):
        raise RuntimeError("Incomplete OOF predictions or selected configuration IDs")

    inner_frame = pd.DataFrame(inner_all)
    outer_frame = pd.DataFrame(outer_all)
    inner_frame["target"] = inner_frame["target"].map(lambda s: targets[int(s)])
    outer_frame["target"] = outer_frame["target"].map(lambda s: targets[int(s)])
    inner_frame.to_csv(tables / "q1_author_family_inner.csv", index=False, encoding="utf-8-sig")
    outer_frame.to_csv(tables / "q1_author_family_outer.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for j, target in enumerate(targets):
        true = y[:, j]
        pred = predictions[:, j]
        counts = np.bincount(selected[:, j], minlength=len(CONFIGS))
        summary_rows.append(
            {
                "target": target,
                "r2_oof": float(r2_score(true, pred)),
                "rmse_oof": float(np.sqrt(mean_squared_error(true, pred))),
                "mae_oof": float(mean_absolute_error(true, pred)),
                "spearman_oof": float(spearmanr(true, pred).statistic),
                "selected_config_ids_by_outer_fold": "",
                "outer_fold_config_frequency": json.dumps(
                    {CONFIGS[i]["config_id"]: int(counts[i]) for i in range(len(CONFIGS))},
                    ensure_ascii=False,
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["selected_config_ids_by_outer_fold"] = [
        ";".join(
            outer_frame.loc[
                (outer_frame.target == target) & (outer_frame.outer_fold == k), "config_id"
            ].iloc[0]
            for k in range(N_OUTER)
        )
        for target in targets
    ]
    summary.to_csv(tables / "q1_author_family_metrics.csv", index=False, encoding="utf-8-sig")

    np.savez_compressed(
        ARTIFACTS / "q1_author_benchmark.npz",
        oof_pred=predictions,
        oof_true=y,
        selected_config_index=selected,
        outer_fold_by_row=outer_fold_by_row,
        beers=beers,
        target_names=targets.astype(str),
        config_ids=np.asarray([c["config_id"] for c in CONFIGS], dtype=str),
        outer_seed=np.asarray(SEED, dtype=np.int64),
        n_outer=np.asarray(N_OUTER, dtype=np.int8),
        n_inner=np.asarray(N_INNER, dtype=np.int8),
        selection_metric=np.asarray(
            "mean inner-fold R2, selected separately per target per outer fold", dtype=str
        ),
        model_scope=np.asarray(
            "authors' sklearn GradientBoostingRegressor family; reduced four-configuration nested search",
            dtype=str,
        ),
    )
    elapsed = time.perf_counter() - started
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"completed_seconds={elapsed:.2f}\n")
    print(
        f"Completed in {elapsed / 60:.1f} min; saved {ARTIFACTS / 'q1_author_benchmark.npz'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
