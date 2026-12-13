
"""Nested, leakage-controlled multiresponse prediction and measured-score grading.

All reported performance is outer-fold
performance; full-data models are exclusively for subsequent design/inference.
"""

import os

for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(_key, "3")
from pathlib import Path
import argparse
import json
import time
import warnings
import copy
import ast
import hashlib
import inspect
import textwrap
import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, confusion_matrix
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt

from common import (
    ROOT,
    ARTIFACTS,
    TABLES,
    FIGURES,
    COLORS,
    PALETTE,
    metrics,
    grade_metrics,
    set_style,
    savefig,
    panel_label,
    write_json,
)
from data import load_data

SEED = 20261027
FAMILIES = {
    "Ridge": [{"alpha": 100}, {"alpha": 1000}],
    "PLS": [{"n_components": 5}, {"n_components": 10}],
    "ExtraTrees": [{"min_samples_leaf": 2}, {"min_samples_leaf": 5}],
    "Nature_GBR": [{"max_depth": 1}, {"max_depth": 2}],
    "CatBoost": [{"depth": 3}, {"depth": 4}],
    "CatBoost_network": [{"depth": 3}, {"depth": 4}],
}
FAMILY_NAMES = list(FAMILIES)
DISPLAY = {
    "Mean": "均值基线",
    "Ridge": "岭回归",
    "PLS": "PLS",
    "ExtraTrees": "极端随机树",
    "Nature_GBR": "浅层GBR对照",
    "CatBoost": "联合CatBoost",
    "CatBoost_network": "先验与模块增强",
    "Adaptive_ensemble": "嵌套自适应集成",
}


# 预处理参数由拟合时的训练样本确定。
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Fit missingness, scale and optional unsupervised modules on training only."""

    def __init__(self, augmented=False):
        self.augmented = augmented

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=True).fit(X)
        filled = self.imputer_.transform(X)
        self.scaler_ = StandardScaler().fit(filled)
        z = self.scaler_.transform(filled)
        self.modules_ = []
        self.priors_ = []
        if self.augmented:
            corr = pd.DataFrame(X).corr(method="spearman").fillna(0).to_numpy(copy=True)
            np.fill_diagonal(corr, 1)
            distance = np.clip(1 - abs(corr), 0, 1)
            cl = fcluster(
                linkage(squareform(distance, checks=False), method="average"),
                t=0.55,
                criterion="distance",
            )
            for group in np.unique(cl):
                idx = np.flatnonzero(cl == group)
                if len(idx) >= 3:
                    _, _, vt = np.linalg.svd(z[:, idx], full_matrices=False)
                    v = vt[0]
                    if v[np.argmax(abs(v))] < 0:
                        v = -v
                    self.modules_.append((idx, v))
            dictionary = TABLES / "feature_dictionary.csv"
            if dictionary.exists():
                meta = pd.read_csv(dictionary).set_index("field_name")
                self.feature_names_ = load_data()["feature_names"].astype(str).tolist()
                for j, name in enumerate(self.feature_names_):
                    if name not in meta.index:
                        continue
                    row = meta.loc[name]
                    try:
                        threshold = float(row.get("threshold", np.nan))
                    except (ValueError, TypeError):
                        continue
                    transform = str(row.get("transform", ""))
                    unit = str(row.get("unit", ""))
                    tunit = str(row.get("threshold_unit", ""))
                    if (
                        threshold > 0
                        and "log10" in transform
                        and unit == tunit
                        and unit not in ["", "unknown", "nan"]
                    ):
                        self.priors_.append(
                            (j, np.log10(threshold), str(row.get("origin", "unknown")))
                        )
        return self

    def transform(self, X):
        z = self.scaler_.transform(self.imputer_.transform(np.asarray(X, float)))
        extras = []
        for idx, v in self.modules_:
            extras.append((z[:, idx] @ v)[:, None])
        if self.priors_:
            original = self.imputer_.transform(np.asarray(X, float))
            groups = {s for _, _, s in self.priors_}
            for source in sorted(groups):
                prior = [
                    original[:, j] - threshold for j, threshold, s in self.priors_ if s == source
                ]
                a = np.asarray(prior).T
                extras.extend([np.mean(a, axis=1)[:, None], np.mean(a > 0, axis=1)[:, None]])
        return np.column_stack([z] + extras) if extras else z


# 封装候选模型族及其训练和预测过程。
class Candidate:
    def __init__(self, family, params, seed=SEED):
        self.family, self.params, self.seed = family, params, seed

    def fit(self, X, Y):
        self.builder = FeatureBuilder(self.family == "CatBoost_network").fit(X)
        Z = self.builder.transform(X)
        self.ymean = np.mean(Y, axis=0)
        self.ysd = np.std(Y, axis=0)
        self.ysd = np.maximum(self.ysd, 0.05)
        T = (Y - self.ymean) / self.ysd
        p = self.params
        if self.family == "Ridge":
            self.model = Ridge(alpha=p["alpha"])
        elif self.family == "PLS":
            self.model = PLSRegression(
                n_components=min(p["n_components"], len(X) - 2), scale=False, max_iter=500
            )
        elif self.family == "ExtraTrees":
            self.model = ExtraTreesRegressor(
                n_estimators=240,
                max_features=0.8,
                min_samples_leaf=p["min_samples_leaf"],
                n_jobs=3,
                random_state=self.seed,
            )
        elif self.family == "Nature_GBR":
            self.model = MultiOutputRegressor(
                GradientBoostingRegressor(
                    n_estimators=140,
                    learning_rate=0.04,
                    max_depth=p["max_depth"],
                    min_samples_leaf=5,
                    max_features=0.8,
                    subsample=0.8,
                    loss="squared_error",
                    random_state=self.seed,
                ),
                n_jobs=3,
            )
        elif self.family.startswith("CatBoost"):
            self.groups = [
                np.r_[np.arange(0, 15), np.arange(50, 65)],
                np.r_[np.arange(15, 30), np.arange(65, 80)],
                np.r_[np.arange(30, 50), np.arange(80, 100)],
            ]
            self.model = []
            self.iterations_ = []
            fit_idx, stop_idx = train_test_split(
                np.arange(len(Z)), test_size=0.2, random_state=self.seed
            )
            for idx in self.groups:
                args = dict(
                    depth=p["depth"],
                    learning_rate=0.045,
                    l2_leaf_reg=20,
                    loss_function="MultiRMSE",
                    random_seed=self.seed,
                    thread_count=int(os.environ.get("MATHORCUP_THREADS", "8")),
                    verbose=False,
                    allow_writing_files=False,
                )
                probe = CatBoostRegressor(iterations=600, **args)
                probe.fit(
                    Z[fit_idx],
                    T[fit_idx][:, idx],
                    eval_set=(Z[stop_idx], T[stop_idx][:, idx]),
                    early_stopping_rounds=45,
                    use_best_model=True,
                )
                n_iterations = max(60, int(probe.get_best_iteration()) + 1)
                model = CatBoostRegressor(iterations=n_iterations, **args)
                model.fit(Z, T[:, idx])
                self.model.append(model)
                self.iterations_.append(n_iterations)
            return self
        else:
            raise ValueError(self.family)
        with warnings.catch_warnings(), threadpool_limits(limits=3):
            warnings.simplefilter("ignore")
            self.model.fit(Z, T)
        return self

    def predict(self, X):
        Z = self.builder.transform(X)
        if self.family.startswith("CatBoost"):
            out = np.zeros((len(X), len(self.ymean)))
            for model, idx in zip(self.model, self.groups):
                out[:, idx] = model.predict(Z)
        else:
            out = self.model.predict(Z)
        return np.asarray(out) * self.ysd + self.ymean


# 将子类评分限制在对应大类评分之内。
def hierarchy_project(raw):
    a = np.clip(raw, 0, 6).copy()
    for start in [0, 5, 10, 15, 20, 25]:
        a[:, start + 1 : start + 5] = np.minimum(a[:, start + 1 : start + 5], a[:, start, None])
    return a


# 利用内层折外预测估计集成权重并进行收缩。
def learn_weights(preds, Y):
    """Convex weights, target weights shrunk toward a global inner-OOF weight."""
    P = np.stack(preds, axis=-1)
    m = P.shape[-1]
    sd = np.maximum(Y.std(axis=0), 0.05)
    A = (P - Y[..., None]) / sd[None, :, None]
    cov = np.einsum("ntm,ntk->mk", A, A) / (A.shape[0] * A.shape[1])
    prior = np.ones(m) / m
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
    res = minimize(
        lambda w: float(w @ cov @ w + 0.015 * np.sum((w - prior) ** 2)),
        prior,
        method="SLSQP",
        bounds=[(0, 1)] * m,
        constraints=cons,
        options={"ftol": 1e-10},
    )
    global_w = res.x if res.success else prior
    weights = []
    for j in range(Y.shape[1]):
        err = A[:, j, :]
        c = err.T @ err / len(err)
        rr = minimize(
            lambda w: float(w @ c @ w + 0.15 * np.sum((w - global_w) ** 2)),
            global_w,
            method="SLSQP",
            bounds=[(0, 1)] * m,
            constraints=cons,
            options={"ftol": 1e-9},
        )
        weights.append(rr.x if rr.success else global_w)
    return np.asarray(weights), global_w


class Predictor:
    def __init__(self, models, weights, feature_names, target_names, conformal=None):
        self.models, self.weights = models, weights
        self.feature_names, self.target_names = feature_names, target_names
        self.conformal = conformal

    def predict(self, X):
        P = np.stack([model.predict(X) for model in self.models], axis=-1)
        y = np.einsum("ntm,tm->nt", P, self.weights)
        raw = hierarchy_project(y[:, 50:])
        out = {"z": y[:, :50], "raw": raw, "grade": np.floor(raw + 0.5).astype(int)}
        if self.conformal is not None:
            model, q = self.conformal
            c = model.predict(X)
            # Inclusion of the full-data point can only widen the calibrated set.
            out["lower_z"] = np.minimum(c[:, :50] - q[:50], out["z"])
            out["upper_z"] = np.maximum(c[:, :50] + q[:50], out["z"])
            out["lower_raw"] = np.clip(np.minimum(c[:, 50:] - q[50:], raw), 0, 6)
            out["upper_raw"] = np.clip(np.maximum(c[:, 50:] + q[50:], raw), 0, 6)
        return out

    def predict_z(self, X):
        return self.predict(X)["z"]


# 缓存标识绑定数据顺序、标签和特征语义。
def cache_identity(X, Y):
    """Bind cached folds to exact row order, labels, feature semantics and code."""
    identity = {
        "schema": 1,
        "seed": SEED,
        "shape_X": list(X.shape),
        "shape_Y": list(Y.shape),
        "families": FAMILIES,
    }
    for label, array in [("X", X), ("Y", Y)]:
        identity[label + "_sha256"] = hashlib.sha256(
            np.ascontiguousarray(array, dtype="<f8").tobytes()
        ).hexdigest()
    training_ast = "\n".join(
        ast.dump(ast.parse(textwrap.dedent(inspect.getsource(obj))), include_attributes=False)
        for obj in [FeatureBuilder, Candidate]
    )
    identity["training_code_ast_sha256"] = hashlib.sha256(training_ast.encode()).hexdigest()
    meta = pd.read_csv(TABLES / "feature_dictionary.csv")
    columns = [
        c
        for c in ["field_name", "transform", "unit", "threshold", "threshold_unit", "origin"]
        if c in meta
    ]
    identity["feature_semantics_sha256"] = hashlib.sha256(
        meta[columns].to_json(orient="records").encode()
    ).hexdigest()
    import catboost, sklearn

    identity["versions"] = {"catboost": catboost.__version__, "sklearn": sklearn.__version__}
    return identity


def ensure_cache_identity(cache, tag, X, Y):
    expected = cache_identity(X, Y)
    path = cache / f"{tag}_identity.json"
    if path.exists():
        if json.loads(path.read_text("utf-8")) != expected:
            raise ValueError(
                f"Cache input/protocol identity changed for {tag}; preserve/rename the old cache before a clean rerun"
            )
    else:
        existing = list(cache.glob(f"{tag}_*.npz")) + list(cache.glob(f"{tag}_*_selected.joblib"))
        if existing:
            raise ValueError(
                f"Unidentified legacy cache for {tag}; it is not reused automatically. See README for verified cache migration."
            )
        write_json(path, expected)


def record_verified_cache_identities():
    """One-time migration of this run only, after independent replay checks."""
    core_path = ROOT / "verification/core_independent_check.json"
    audit_path = ARTIFACTS / "q1_weight_solver_audit.json"
    if not core_path.exists() or json.loads(core_path.read_text("utf-8")).get("status") != "passed":
        raise ValueError(
            "Independent core data/OOF/model replay verification must pass before legacy cache identities are recorded"
        )
    if not audit_path.exists():
        raise ValueError("A completed weight-solver audit is required")
    d = load_data()
    X = d["X_raw"].astype(float)
    Y = np.column_stack([d["y_z"], d["y_raw"]])
    s = np.load(ARTIFACTS / "splits.npz")
    cache = ARTIFACTS / "q1_cache"
    for fold in range(3):
        tr = s[f"train_{fold}"]
        write_json(cache / f"outer{fold}_identity.json", cache_identity(X[tr], Y[tr]))
    write_json(cache / "final_identity.json", cache_identity(X, Y))
    print("Recorded exact identities for the four independently replay-verified cache scopes.")


# 在外层划分内选择模型，避免测试折参与训练选择。
def nested_fit(X, Y, tag, testX=None):
    cache = ARTIFACTS / "q1_cache"
    cache.mkdir(exist_ok=True)
    ensure_cache_identity(cache, tag, X, Y)
    inner = list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(X))
    inner_preds = []
    models = []
    selected = []
    for name, grid in FAMILIES.items():
        candidates = []
        for g, params in enumerate(grid):
            file = cache / f"{tag}_{name}_{g}.npz"
            if file.exists():
                oof = np.load(file)["pred"]
            else:
                oof = np.zeros_like(Y)
                for k, (tr, va) in enumerate(inner):
                    model = Candidate(name, params, SEED + k).fit(X[tr], Y[tr])
                    oof[va] = model.predict(X[va])
                np.savez_compressed(file, pred=oof)
            sd = np.maximum(Y.std(axis=0), 0.05)
            score = float(np.mean(((Y - oof) / sd) ** 2))
            candidates.append((score, g, params, oof))
        score, g, params, oof = min(candidates, key=lambda v: v[0])
        model_file = cache / f"{tag}_{name}_selected.joblib"
        if model_file.exists():
            model = joblib.load(model_file)
        else:
            model = Candidate(name, params).fit(X, Y)
            joblib.dump(model, model_file, compress=3)
        inner_preds.append(oof)
        models.append(model)
        selected.append(
            {
                "scope": tag,
                "family": name,
                "params": params,
                "inner_normalized_mse": score,
                "selected_iterations": getattr(model, "iterations_", None),
            }
        )
        print(tag, name, params, "inner loss", round(score, 4), flush=True)
    weights, global_w = learn_weights(inner_preds, Y)
    predictor = Predictor(models, weights, [], [])
    return predictor, selected, inner_preds, global_w


# 将数据拆为拟合集和校准集，以残差估计预测区间。
def conformal_fit(X, Y, seed=SEED):
    proper, cal = train_test_split(np.arange(len(X)), test_size=0.25, random_state=seed)
    fixed = Candidate("CatBoost", {"depth": 3}, seed).fit(X[proper], Y[proper])
    residual = abs(Y[cal] - fixed.predict(X[cal]))
    rank = min(int(np.ceil((len(cal) + 1) * 0.95)), len(cal))
    q = np.sort(residual, axis=0)[rank - 1]
    return (fixed, q), {
        "proper_n": len(proper),
        "calibration_n": len(cal),
        "order_statistic": rank,
        "nominal_coverage": 0.95,
        "base": "fixed depth-3 joint CatBoost; calibration labels excluded from all fitting/selection",
    }


def run():
    started = time.perf_counter()
    d = load_data()
    X = d["X_raw"].astype(float)
    Y = np.column_stack([d["y_z"], d["y_raw"]])
    names = d["target_names"].astype(str)
    n = len(X)
    ARTIFACTS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    write_json(
        ARTIFACTS / "q1_preregistered_config.json",
        {
            "seed": SEED,
            "outer_folds": 3,
            "inner_folds": 3,
            "family_grid": FAMILIES,
            "catboost_iterations": "20% internal training-only early stopping (patience45, cap600), then refit all training data with max(60,best_iteration+1)",
            "ensemble_target_regularization": 0.15,
            "global_weight_regularization": 0.015,
            "comparison": "identical X/Y/train-test indices for all methods; shallow GBR is a baseline, separate author-parameter-family benchmark is reported",
            "grade_definition": "rounded empirical beer-wise mean, floor(mean+0.5)",
            "uncertainty": "separate fixed-base split conformal 75/25; intervals expanded to contain main point",
        },
    )
    splits = np.load(ARTIFACTS / "splits.npz", allow_pickle=False)
    oof = {name: np.zeros_like(Y) for name in ["Mean"] + FAMILY_NAMES + ["Adaptive_ensemble"]}
    low = np.zeros_like(Y)
    high = np.zeros_like(Y)
    fold_id = np.zeros(n, int)
    selections = []
    weight_rows = []
    calibration = []
    fold_models = []
    stress = []
    fold_metrics = []
    for k in range(3):
        tr, te = splits[f"train_{k}"], splits[f"test_{k}"]
        print("OUTER", k, "train", len(tr), "test", len(te), flush=True)
        predictor, selected, inner_preds, gw = nested_fit(X[tr], Y[tr], f"outer{k}")
        selections.extend(selected)
        for j, name in enumerate(FAMILY_NAMES):
            oof[name][te] = predictor.models[j].predict(X[te])
        oof["Mean"][te] = Y[tr].mean(axis=0)
        oof["Adaptive_ensemble"][te] = np.einsum(
            "ntm,tm->nt",
            np.stack([oof[name][te] for name in FAMILY_NAMES], axis=-1),
            predictor.weights,
        )
        conf, meta = conformal_fit(X[tr], Y[tr], SEED + k)
        predictor.conformal = conf
        out = predictor.predict(X[te])
        low[te] = np.column_stack([out["lower_z"], out["lower_raw"]])
        high[te] = np.column_stack([out["upper_z"], out["upper_raw"]])
        fold_id[te] = k
        calibration.append({"fold": k, **meta})
        joblib.dump(predictor, ARTIFACTS / f"q1_outer{k}.joblib", compress=3)
        fold_models.append(predictor)
        for t in range(100):
            for j, name in enumerate(FAMILY_NAMES):
                weight_rows.append(
                    {
                        "fold": k,
                        "target": str(names[t % 50]),
                        "head": "z" if t < 50 else "raw",
                        "family": name,
                        "weight": predictor.weights[t, j],
                        "global_weight": gw[j],
                    }
                )
        for name in oof:
            fold_metrics.append(
                {
                    "fold": k,
                    "model": name,
                    **metrics(Y[te, :50], oof[name][te, :50]),
                    **grade_metrics(Y[te, 50:], hierarchy_project(oof[name][te, 50:])),
                }
            )
        # Held-out stress: no refitting or test-dependent feature selection.
        for kind in ["random_missing", "block_missing", "measurement_noise"]:
            for level in (
                [0, 0.1, 0.25, 0.5] if kind != "measurement_noise" else [0, 0.05, 0.15, 0.3]
            ):
                for repeat in range(3):
                    rng = np.random.default_rng(SEED + 100 * k + repeat)
                    xx = X[te].copy()
                    if kind == "random_missing":
                        xx[rng.random(xx.shape) < level] = np.nan
                    elif kind == "block_missing":
                        idx = rng.choice(
                            xx.shape[1], int(round(xx.shape[1] * level)), replace=False
                        )
                        xx[:, idx] = np.nan
                    else:
                        xx += rng.normal(size=xx.shape) * np.nanstd(X[tr], axis=0) * level
                    pred = predictor.predict(xx)
                    stress.append(
                        {
                            "fold": k,
                            "kind": kind,
                            "level": level,
                            "repeat": repeat,
                            **metrics(Y[te, :50], pred["z"]),
                            **grade_metrics(Y[te, 50:], pred["raw"]),
                        }
                    )
        print("outer result", k, metrics(Y[te, :50], oof["Adaptive_ensemble"][te, :50]), flush=True)
    summary = []
    target_rows = []
    for name, pred in oof.items():
        raw = hierarchy_project(pred[:, 50:])
        m = metrics(Y[:, :50], pred[:, :50])
        g = grade_metrics(Y[:, 50:], raw)
        summary.append({"model": name, **m, **g, "raw_mae": float(abs(raw - Y[:, 50:]).mean())})
        for j, target in enumerate(names):
            target_rows.append(
                {
                    "model": name,
                    "target": str(target),
                    "r2": r2_score(Y[:, j], pred[:, j]),
                    "mae": mean_absolute_error(Y[:, j], pred[:, j]),
                    "rmse": np.sqrt(np.mean((Y[:, j] - pred[:, j]) ** 2)),
                    "raw_mae": mean_absolute_error(Y[:, j + 50], raw[:, j]),
                    "coverage95_z": float(((Y[:, j] >= low[:, j]) & (Y[:, j] <= high[:, j])).mean())
                    if name == "Adaptive_ensemble"
                    else np.nan,
                }
            )
    pd.DataFrame(summary).to_csv(
        TABLES / "q1_model_comparison.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(target_rows).to_csv(
        TABLES / "q1_target_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(fold_metrics).to_csv(
        TABLES / "q1_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(weight_rows).to_csv(
        TABLES / "q1_ensemble_weights.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(stress).to_csv(TABLES / "q1_stress_tests.csv", index=False, encoding="utf-8-sig")
    write_json(ARTIFACTS / "q1_selection.json", selections)
    write_json(ARTIFACTS / "q1_conformal_design.json", calibration)
    np.savez_compressed(
        ARTIFACTS / "q1_outer_predictions.npz", **oof, truth=Y, lower=low, upper=high, fold=fold_id
    )
    # Paired beer-wise resampling describes uncertainty of this cross-fitted comparison.
    rng = np.random.default_rng(SEED)
    boot = []
    for b in range(1000):
        idx = np.concatenate(
            [
                rng.choice(np.flatnonzero(d["styles"] == s), sum(d["styles"] == s), replace=True)
                for s in np.unique(d["styles"])
            ]
        )
        new = metrics(Y[idx, :50], oof["Adaptive_ensemble"][idx, :50])
        base = metrics(Y[idx, :50], oof["Nature_GBR"][idx, :50])
        boot.append(
            {
                "replicate": b,
                "delta_r2": new["r2_macro"] - base["r2_macro"],
                "delta_mae": base["mae_macro"] - new["mae_macro"],
            }
        )
    pd.DataFrame(boot).to_csv(TABLES / "q1_paired_bootstrap.csv", index=False)
    final, selected, _, gw = nested_fit(X, Y, "final")
    final.feature_names = d["feature_names"].astype(str).tolist()
    final.target_names = names.tolist()
    final.conformal, final_cal = conformal_fit(X, Y, SEED)
    joblib.dump(final, ARTIFACTS / "q1_predictor.joblib", compress=3)
    full = final.predict(X)
    export_predictions(d, full, oof, low, high)
    write_json(
        ARTIFACTS / "q1_run_summary.json",
        {
            "seconds": time.perf_counter() - started,
            "summary": summary,
            "paired_r2_interval": np.quantile([b["delta_r2"] for b in boot], [0.025, 0.5, 0.975]),
            "paired_mae_interval": np.quantile([b["delta_mae"] for b in boot], [0.025, 0.5, 0.975]),
            "interval_coverage_z": float(
                ((Y[:, :50] >= low[:, :50]) & (Y[:, :50] <= high[:, :50])).mean()
            ),
            "interval_coverage_raw": float(
                ((Y[:, 50:] >= low[:, 50:]) & (Y[:, 50:] <= high[:, 50:])).mean()
            ),
            "final_selection": selected,
            "final_calibration": final_cal,
            "seed": SEED,
            "note": "Bootstrap intervals conditional on these outer splits; 0.21 in the published paper is a different test protocol.",
        },
    )
    make_figures()
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print("Q1 complete", round(time.perf_counter() - started, 1), "seconds", flush=True)


# 汇出折外预测及完整模型预测结果。
def export_predictions(d, full, oof, low, high):
    out = []
    cross = oof["Adaptive_ensemble"]
    cross_raw = hierarchy_project(cross[:, 50:])
    cross_grade = np.floor(cross_raw + 0.5).astype(int)
    for i, beer in enumerate(d["beers"]):
        for j, name in enumerate(d["target_names"]):
            out.append(
                {
                    "beer": int(beer),
                    "style": str(d["styles"][i]),
                    "target": str(name),
                    "observed_raw_mean": d["y_raw"][i, j],
                    "observed_consensus_grade": int(d["y_grade"][i, j]),
                    "oof_z": cross[i, j],
                    "oof_raw_mean": cross_raw[i, j],
                    "oof_grade": int(cross_grade[i, j]),
                    "oof_lower95_raw": low[i, j + 50],
                    "oof_upper95_raw": high[i, j + 50],
                    "fullfit_raw_mean": full["raw"][i, j],
                    "fullfit_grade": int(full["grade"][i, j]),
                    "status": "oof=held-out verification; fullfit=full-data design, not generalization score",
                }
            )
    pd.DataFrame(out).to_csv(TABLES / "q1_all_scores.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(ARTIFACTS / "q1_fullfit_predictions.npz", **full)


def make_figures():
    set_style()
    d = load_data()
    p = np.load(ARTIFACTS / "q1_outer_predictions.npz")
    comp = pd.read_csv(TABLES / "q1_model_comparison.csv")
    tm = pd.read_csv(TABLES / "q1_target_metrics.csv")
    ens = p["Adaptive_ensemble"]
    truth = p["truth"]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 4.8), sharey=True, layout="constrained")
    ordered = comp.sort_values("r2_macro")
    colors = [
        PALETTE["teal"] if m == "Adaptive_ensemble" else PALETTE["blue"] for m in ordered.model
    ]
    yy = np.arange(len(ordered))
    axs[0].barh(yy, ordered.r2_macro, color=colors)
    axs[0].set_yticks(yy, [DISPLAY[m] for m in ordered.model])
    axs[0].axvline(0, c="#68767D", lw=0.7)
    axs[0].set_xlabel("宏平均 R²\n对称对数刻度")
    axs[0].set_xscale("symlog", linthresh=0.1)
    axs[0].grid(axis="x")
    axs[1].barh(yy, ordered.mae_macro, color=colors)
    axs[1].set_xlim(0, max(ordered.mae_macro) * 1.24)
    axs[1].set_xlabel("标准化宏平均 MAE")
    axs[1].grid(axis="x")
    for row, y in zip(ordered.itertuples(), yy):
        axs[0].annotate(
            f"{row.r2_macro:.3f}",
            (row.r2_macro, y),
            xytext=(4 if row.r2_macro >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if row.r2_macro >= 0 else "right",
            va="center",
            fontsize=8,
        )
        axs[1].annotate(
            f"{row.mae_macro:.3f}",
            (row.mae_macro, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    axs[0].margins(x=0.24)
    axs[1].margins(x=0.3)
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    savefig(fig, "fig06_prediction_models")
    selected = tm[tm.model == "Adaptive_ensemble"].sort_values("r2")
    fig, ax = plt.subplots(figsize=(7.4, 10.8), layout="constrained")
    g = tm.pivot(index="target", columns="model", values="r2").loc[
        selected.target, ["Nature_GBR", "CatBoost", "CatBoost_network", "Adaptive_ensemble"]
    ]
    im = ax.imshow(
        g,
        cmap="YlGnBu",
        aspect="auto",
        vmin=min(-0.1, float(g.min().min())),
        vmax=max(0.8, g.max().max()),
    )
    ax.set_yticks(range(len(g)), g.index, fontsize=9)
    ax.set_xticks(range(4), [DISPLAY[c] for c in g.columns], rotation=20, ha="right", fontsize=9)
    fig.colorbar(im, ax=ax, label="折外 R²", shrink=0.6)
    savefig(fig, "fig07_all_target_performance")
    fig, axs = plt.subplots(2, 3, figsize=(7.8, 7), layout="constrained")
    indices = [
        int(np.where(d["target_names"] == s)[0][0])
        for s in ["A_malt_all", "F_hops_all", "bitternes", "acidity", "dms", "overall"]
    ]
    for ax, j in zip(axs.flat, indices):
        ax.scatter(
            truth[:, j], ens[:, j], s=11, alpha=0.6, color=PALETTE["blue"], edgecolors="none"
        )
        lim = [min(truth[:, j].min(), ens[:, j].min()), max(truth[:, j].max(), ens[:, j].max())]
        ax.plot(lim, lim, "--", c="#707C82", lw=0.9)
        ax.set_title(str(d["target_names"][j]) + f"  R²={r2_score(truth[:, j], ens[:, j]):.2f}")
        ax.set(xlabel="实测标准化评分", ylabel="折外预测")
    savefig(fig, "fig08_oof_scatter")
    fig = plt.figure(figsize=(8.2, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1.6, 1])
    ax_matrix = fig.add_subplot(grid[0, 0])
    ax_distribution = fig.add_subplot(grid[1, 0])
    ax_style = fig.add_subplot(grid[:, 1])
    axs = [ax_matrix, ax_style]
    raw = hierarchy_project(ens[:, 50:])
    a = np.floor(truth[:, 50:] + 0.5).astype(int)
    b = np.floor(raw + 0.5).astype(int)
    cm = confusion_matrix(a.ravel(), b.ravel(), labels=range(7))
    fraction = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = axs[0].imshow(fraction, cmap="Blues", vmin=0, vmax=1)
    axs[0].set(xticks=range(7), yticks=range(7), xlabel="预测共识等级", ylabel="实测均值共识等级")
    axs[0].set_yticks(range(7), [f"{i} (n={cm[i].sum()})" for i in range(7)], fontsize=8.5)
    for i in range(7):
        for j in range(7):
            if cm[i, j] > 0:
                axs[0].text(
                    j,
                    i,
                    f"{fraction[i, j]:.1%}" if fraction[i, j] < 0.01 else f"{fraction[i, j]:.0%}",
                    ha="center",
                    va="center",
                    color="white" if fraction[i, j] > 0.55 else "#243D4D",
                    fontsize=8,
                )
    color_axes = axs[0].inset_axes([1.04, 0, 0.04, 1])
    fig.colorbar(im, cax=color_axes, label="行内比例")
    levels = np.arange(7)
    total = a.size
    ax_distribution.bar(
        levels - 0.18,
        np.bincount(a.ravel(), minlength=7) / total,
        width=0.36,
        color=PALETTE["blue"],
        label="实测均值共识",
    )
    ax_distribution.bar(
        levels + 0.18,
        np.bincount(b.ravel(), minlength=7) / total,
        width=0.36,
        color=PALETTE["teal"],
        label="折外预测共识",
    )
    ax_distribution.set(xticks=levels, xlabel="共识等级", ylabel="啤酒—属性格比例")
    ax_distribution.legend(fontsize=8.5, frameon=False)
    by = []
    for s in np.unique(d["styles"]):
        ix = d["styles"] == s
        by.append((s, np.mean(abs(raw[ix] - truth[ix, 50:])), ix.sum()))
    by.sort(key=lambda x: x[1])
    axs[1].barh([f"{s} (n={n})" for s, _, n in by], [v for _, v, _ in by], color=PALETTE["teal"])
    axs[1].tick_params(axis="y", labelsize=10)
    axs[1].set_xlabel("原始0–6量表均值 MAE")
    panel_label(ax_matrix, "a")
    panel_label(ax_distribution, "b")
    panel_label(ax_style, "c")
    savefig(fig, "fig09_grades_and_styles")
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 4.3), layout="constrained")
    cov = ((truth >= p["lower"]) & (truth <= p["upper"])).mean(axis=0)
    width = (p["upper"] - p["lower"]).mean(axis=0)
    axs[0].scatter(width[:50], cov[:50], color=PALETTE["blue"], s=30, label="标准化属性")
    axs[0].axhline(0.95, ls="--", c=PALETTE["red"], lw=1, label="名义95%")
    axs[0].set(xlabel="平均区间宽度（z）", ylabel="外层实测覆盖率", ylim=(0.65, 1.01))
    axs[0].legend()
    axs[0].grid()
    j = int(np.where(d["target_names"] == "overall")[0][0])
    idx = np.argsort(truth[:, j])[::5]
    axs[1].vlines(
        range(len(idx)),
        p["lower"][idx, j],
        p["upper"][idx, j],
        color="#B5CCD9",
        lw=1.3,
        label="95%预测区间",
    )
    axs[1].scatter(range(len(idx)), truth[idx, j], s=12, c=PALETTE["gold"], label="实测")
    axs[1].scatter(range(len(idx)), ens[idx, j], s=9, c=PALETTE["blue"], label="点预测")
    axs[1].set(xlabel="总体喜好排序后的抽样啤酒", ylabel="标准化评分")
    axs[1].legend(ncol=3, fontsize=8)
    savefig(fig, "fig10_conformal_coverage")
    st = pd.read_csv(TABLES / "q1_stress_tests.csv")
    fig, axs = plt.subplots(1, 3, figsize=(8.3, 3.7), layout="constrained")
    for ax, (kind, title) in zip(
        axs,
        [
            ("random_missing", "随机缺失"),
            ("block_missing", "整组成分缺失"),
            ("measurement_noise", "测量噪声"),
        ],
    ):
        sub = st[st.kind == kind]
        group = sub.groupby("level").r2_macro
        mean = group.mean()
        sd = group.std()
        ax.plot(mean.index, mean.values, "o-", c=PALETTE["blue"])
        ax.fill_between(mean.index, mean - sd, mean + sd, color="#C7DFE4", alpha=0.6)
        ax.set(title=title, xlabel="缺失比例 / 噪声标准差倍数", ylabel="外层宏平均 R²")
        ax.grid()
    savefig(fig, "fig11_missing_noise_robustness")
    w = pd.read_csv(TABLES / "q1_ensemble_weights.csv")
    w = w[w["head"] == "z"].groupby(["target", "family"]).weight.mean().unstack()[FAMILY_NAMES]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.8), layout="constrained")
    groups = {
        "香气": [n for n in w.index if n.startswith("A_")],
        "风味": [n for n in w.index if n.startswith("F_")],
        "口感及扩展": [n for n in w.index if not n.startswith(("A_", "F_"))],
    }
    bottom = np.zeros(3)
    for k, name in enumerate(FAMILY_NAMES):
        vals = [w.loc[idx, name].mean() for idx in groups.values()]
        axs[0].bar(list(groups), vals, bottom=bottom, color=COLORS[k], label=DISPLAY[name])
        bottom += vals
    axs[0].set_ylabel("训练内学得的平均集成权重")
    axs[0].legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, frameon=False)
    strong_path = TABLES / "q1_strong_comparison_bootstrap.csv"
    if strong_path.exists():
        boot = pd.read_csv(strong_path)
        delta_r2 = boot.delta_r2_main_minus_author
        baseline = "作者GBR参数族四配置"
    else:
        strong_path = TABLES / "q1_paired_bootstrap.csv"
        boot = pd.read_csv(strong_path)
        delta_r2 = boot.delta_r2
        baseline = "浅层GBR内部对照"
    axs[1].hist(delta_r2, bins=30, color=PALETTE["teal"], alpha=0.9)
    lo, hi = np.quantile(delta_r2, [0.025, 0.975])
    axs[1].axvspan(lo, hi, color=PALETTE["gold"], alpha=0.13)
    for quantile in [lo, hi]:
        axs[1].axvline(quantile, color=PALETTE["gold"], lw=1.1, ls=":")
    axs[1].text(
        0.97,
        0.96,
        f"固定OOF的95%百分位区间\n[{lo:.3f}, {hi:.3f}]",
        ha="right",
        va="top",
        transform=axs[1].transAxes,
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    axs[1].axvline(0, c=PALETTE["red"], ls="--")
    axs[1].set(xlabel=f"主模型 − {baseline}\n宏平均 R² 差", ylabel="按风格重采样次数")
    savefig(fig, "fig12_ensemble_and_improvement")
    write_json(
        ARTIFACTS / "q1_figure12_source.json",
        {"bootstrap_table": strong_path.name, "baseline": baseline, "replicates": len(boot)},
    )
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.2), layout="constrained")
    pivot = tm.pivot(index="target", columns="model", values="r2")
    delta = (pivot.CatBoost_network - pivot.CatBoost).sort_values()
    axs[0].scatter(
        np.arange(1, len(delta) + 1),
        delta.values,
        c=np.where(delta.values >= 0, PALETTE["teal"], PALETTE["red"]),
        s=22,
    )
    axs[0].set(
        xlabel="按增强效果排序的50项感官属性", ylabel="先验+模块增强 − 原始CatBoost 的折外 R²"
    )
    axs[0].axhline(0, color="#6F7F88", lw=0.8)
    axs[0].axhline(
        delta.mean(), color=PALETTE["gold"], ls="--", lw=1, label=f"平均差 {delta.mean():.3f}"
    )
    axs[0].legend(fontsize=9)
    err = ens[:, :50] - truth[:, :50]
    corr = np.corrcoef(err.T)
    im = axs[1].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    axs[1].set(xlabel="感官属性序号", ylabel="感官属性序号", title="折外残差相关结构")
    fig.colorbar(im, ax=axs[1], shrink=0.8)
    savefig(fig, "fig13_ablation_and_residuals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--record-verified-cache-identities", action="store_true")
    args = parser.parse_args()
    if args.record_verified_cache_identities:
        record_verified_cache_identities()
    elif args.plots_only:
        make_figures()
    else:
        # Serialize model classes under importable module name q1.
        from q1 import run as imported_run

        imported_run()
