
"""Q3 empirical-marginal Gaussian-copula generation and constrained transfer.

All transforms and distribution estimates are fitted inside the current training
split.  Run from the repository root with ``.venv/Scripts/python solution/q3.py``.
The model operates on complete 231-field chemical spectra. Fields marked as
aggregates remain in the copula unless a supplied formula or strong outer-fold
relation test supports replacement. Candidate reconstruction relations are
diagnosed separately; no regression prediction is silently substituted.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor

from data import ARTIFACTS, FIGURES, TABLES, load_data

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261027
OUTER_FOLDS = 3
INNER_FOLDS = 3
KAPPA_GRID = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)
SYNTHETIC_N = 120
N_VALIDATION_GENERATION = 120
TRANSFER_L1 = 2.0
TRANSFER_TARGET_WEIGHT = 2.0
TRANSFER_ITERATIONS = 180
OUTER_TRANSFER_KAPPA = (
    20.0  # fixed a priori for outer migration proxy validation; not final generation kappa
)
GEN_STYLES = ("Tripel", "Kriek", "Lambic")
SOURCE_STYLE = "Pils/Lager"
TARGET_STYLE = "Tripel"
DEFECTS = ("DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal")
SENSORY_DEFECTS = ("dms", "diacetyl", "X4vg", "t2n", "stale_hops")
EPS = 1e-8


# 以经验秩变换构造高斯分位，处理并列值。
def _normal_scores(x: np.ndarray) -> np.ndarray:
    """Empirical Gaussian-copula transform, robust to ties and small n."""
    n, p = x.shape
    ranks = rankdata(x, axis=0, method="average")
    u = np.clip((ranks - 0.5) / max(n, 1), 1e-5, 1 - 1e-5)
    return ndtri(u)


def _regularized_cov(z: np.ndarray) -> np.ndarray:
    p = z.shape[1]
    if z.shape[0] < 2:
        return np.eye(p)
    # A fixed, explicit diagonal shrinkage is both reproducible and much cheaper
    # than repeatedly fitting Ledoit-Wolf inside the nested style folds.
    cov = np.cov(z, rowvar=False, ddof=1)
    cov = np.atleast_2d((cov + cov.T) / 2)
    diag = np.diag(np.diag(cov))
    cov = 0.85 * cov + 0.15 * diag
    cov += max(float(np.trace(cov) / max(p, 1)), 1.0) * 1e-6 * np.eye(p)
    return cov


@dataclass
class EmpiricalCopula:
    x_sorted: np.ndarray
    global_mu: np.ndarray
    global_cov: np.ndarray
    global_chol: np.ndarray
    style_params: dict
    feature_idx: np.ndarray
    kappa: float

    @classmethod
    def fit(
        cls, x: np.ndarray, styles: np.ndarray, feature_idx: np.ndarray, kappa: float
    ) -> "EmpiricalCopula":
        sub = x[:, feature_idx]
        med = np.nanmedian(sub, axis=0)
        med[~np.isfinite(med)] = 0.0
        sub = np.where(np.isfinite(sub), sub, med)
        z = _normal_scores(sub)
        mu0 = z.mean(axis=0)
        cov0 = _regularized_cov(z)

        def chol(cov):
            jitter = 1e-9
            for _ in range(7):
                try:
                    return np.linalg.cholesky(cov + jitter * np.eye(cov.shape[0]))
                except np.linalg.LinAlgError:
                    jitter *= 10
            eig, vec = np.linalg.eigh((cov + cov.T) / 2)
            return vec @ np.diag(np.sqrt(np.maximum(eig, 1e-8)))

        params = {}
        for s in sorted(set(styles.tolist())):
            zs = z[styles == s]
            n = len(zs)
            mus = zs.mean(axis=0)
            covs = _regularized_cov(zs)
            w = n / (n + max(kappa, 1e-12)) if kappa else 1.0
            mu = w * mus + (1 - w) * mu0
            cov = w * covs + (1 - w) * cov0
            cov = (cov + cov.T) / 2 + 1e-6 * np.eye(cov.shape[0])
            params[s] = (mu, cov, n, chol(cov))
        return cls(
            np.sort(sub, axis=0),
            mu0,
            cov0,
            chol(cov0),
            params,
            np.asarray(feature_idx, int),
            float(kappa),
        )

    def sample(
        self, style: str, n: int, rng: np.random.Generator, conditional: bool = True
    ) -> np.ndarray:
        if style not in self.style_params:
            raise ValueError(f"style not in training data: {style}")
        if conditional:
            mu, _, _, factor = self.style_params[style]
        else:
            mu, factor = self.global_mu, self.global_chol
        z = mu + rng.standard_normal((n, len(mu))) @ factor.T
        u = np.clip(ndtr(z), 0, 1)
        out = np.empty_like(z)
        for j in range(z.shape[1]):
            out[:, j] = np.quantile(self.x_sorted[:, j], u[:, j], method="linear")
        return out


def _fit_imputer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(x, axis=0)
    med[~np.isfinite(med)] = 0.0
    return np.where(np.isfinite(x), x, med), med


def _training_scale(x: np.ndarray) -> np.ndarray:
    """Per-feature robust scale with a training-only dispersion floor."""
    q75 = np.nanquantile(x, 0.75, axis=0)
    q25 = np.nanquantile(x, 0.25, axis=0)
    iqr = q75 - q25
    sd = np.nanstd(x, axis=0)
    floor = 0.1 * sd
    scale = np.maximum(iqr, floor)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    return scale


def _derived_spec(feature_names: np.ndarray) -> tuple[np.ndarray, list[int]]:
    path = TABLES / "feature_dictionary.csv"
    roles = {}
    if path.exists():
        d = pd.read_csv(path)
        d["role"] = d["role"].fillna("").astype(str)
        if {"field_name", "role"}.issubset(d.columns):
            roles = dict(zip(d.field_name.astype(str), d.role.astype(str).str.lower()))
    derived = [i for i, name in enumerate(feature_names) if "derived" in roles.get(str(name), "")]
    # Role labels identify aggregate candidates, not their exact formula. Keep
    # every field in the generation model unless the dictionary supplies a
    # verifiable formula; current dictionary supplies no such expression.
    keep = np.arange(len(feature_names), dtype=int)
    return keep, derived


def _role_indices(feature_names: np.ndarray, role: str) -> list[int]:
    path = TABLES / "feature_dictionary.csv"
    if not path.exists():
        return []
    d = pd.read_csv(path)
    if not {"field_name", "role"}.issubset(d.columns):
        return []
    role_map = dict(zip(d.field_name.astype(str), d.role.fillna("").astype(str).str.lower()))
    return [i for i, n in enumerate(feature_names) if role in role_map.get(str(n), "")]


def _fit_selected_derived(
    x: np.ndarray, names: np.ndarray, roles: list[int], model_choice: dict[str, str]
):
    nonderived = np.asarray([i for i in range(len(names)) if i not in set(roles)], int)
    models = {}
    for field, model_name in model_choice.items():
        j = _find_feature(names, field)
        if j is None:
            continue
        if model_name == "gradient_boosting":
            model = GradientBoostingRegressor(
                n_estimators=80,
                max_depth=2,
                min_samples_leaf=5,
                learning_rate=0.04,
                loss="huber",
                random_state=SEED,
            )
        elif model_name == "extra_trees":
            model = ExtraTreesRegressor(
                n_estimators=80, max_features=0.5, min_samples_leaf=2, n_jobs=1, random_state=SEED
            )
        else:
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(x[:, nonderived], x[:, j])
        models[j] = (model, nonderived)
    return models


# 在外层训练数据中选择衍生字段的重建方式。
def _select_outer_derived_rebuilders(
    raw_outer_train: np.ndarray,
    names: np.ndarray,
    derived: list[int],
    internal: list[int],
    fold: int,
    seed: int,
) -> tuple[dict[str, str], list[dict]]:
    """Select aggregate reconstruction models using only inner CV within outer train."""
    raw = np.asarray(raw_outer_train, float)
    excluded = set(derived) | set(internal)
    predictors = np.asarray([j for j in range(len(names)) if j not in excluded], int)
    if len(raw) < 3 or not len(derived) or not len(predictors):
        return {}, []
    cv = KFold(n_splits=3, shuffle=True, random_state=seed + 1009 * (fold + 1))
    splits = list(cv.split(np.arange(len(raw))))
    all_records = []
    choice = {}
    model_names = ("ridge_scaled", "gradient_boosting", "extra_trees")
    rule = "3-fold KFold within outer-train only; accept mean R2>=0.80, minimum fold R2>=0.75, negative-rate gap<=0.08"
    scope = "raw X[outer_train] only; each inner imputer fit on inner-train; outer-test excluded from model and family selection"
    for j in derived:
        score_rows = {m: [] for m in model_names}
        actual_all = {m: [] for m in model_names}
        pred_all = {m: [] for m in model_names}
        for inner_fold, (fit_idx, val_idx) in enumerate(splits):
            fit_raw = raw[fit_idx]
            val_raw = raw[val_idx]
            xfit, med = _fit_imputer(fit_raw)
            xval = np.where(np.isfinite(val_raw), val_raw, med)
            yfit = fit_raw[:, j]
            yval = val_raw[:, j]
            fit_ok = np.isfinite(yfit)
            val_ok = np.isfinite(yval)
            if fit_ok.sum() < 5 or not val_ok.any():
                continue
            models = {
                "ridge_scaled": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                "gradient_boosting": GradientBoostingRegressor(
                    n_estimators=80,
                    max_depth=2,
                    min_samples_leaf=5,
                    learning_rate=0.04,
                    loss="huber",
                    random_state=seed + fold * 31 + inner_fold,
                ),
                "extra_trees": ExtraTreesRegressor(
                    n_estimators=80,
                    max_features=0.5,
                    min_samples_leaf=2,
                    n_jobs=1,
                    random_state=seed + fold * 31 + inner_fold,
                ),
            }
            for model_name, model in models.items():
                model.fit(xfit[fit_ok][:, predictors], yfit[fit_ok])
                pred = model.predict(xval[val_ok][:, predictors])
                actual = yval[val_ok]
                sst = float(np.sum((actual - actual.mean()) ** 2))
                r2 = float(1 - np.sum((pred - actual) ** 2) / sst) if sst > 1e-12 else np.nan
                rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
                score_rows[model_name].append({"fold": inner_fold, "r2": r2, "rmse": rmse})
                actual_all[model_name].extend(actual.tolist())
                pred_all[model_name].extend(pred.tolist())
        candidates = []
        for model_name in model_names:
            entries = score_rows[model_name]
            r2s = np.asarray([e["r2"] for e in entries], float)
            rmses = np.asarray([e["rmse"] for e in entries], float)
            finite = np.isfinite(r2s)
            mean_r2 = float(np.mean(r2s[finite])) if finite.any() else np.nan
            min_r2 = float(np.min(r2s)) if len(entries) == 3 and finite.all() else np.nan
            mean_rmse = (
                float(np.mean(rmses[np.isfinite(rmses)])) if np.isfinite(rmses).any() else np.nan
            )
            actual = np.asarray(actual_all[model_name], float)
            predicted = np.asarray(pred_all[model_name], float)
            neg_actual = float(np.mean(actual < 0)) if len(actual) else np.nan
            neg_pred = float(np.mean(predicted < 0)) if len(predicted) else np.nan
            gap = (
                float(abs(neg_actual - neg_pred))
                if np.isfinite(neg_actual) and np.isfinite(neg_pred)
                else np.nan
            )
            candidate_score = (
                mean_r2 - 0.25 * gap if np.isfinite(mean_r2) and np.isfinite(gap) else np.nan
            )
            candidates.append(
                {
                    "model": model_name,
                    "mean_r2": mean_r2,
                    "min_r2": min_r2,
                    "mean_rmse": mean_rmse,
                    "actual_negative_rate": neg_actual,
                    "prediction_negative_rate": neg_pred,
                    "negative_rate_gap": gap,
                    "score": candidate_score,
                    "inner_validation_n": int(len(actual)),
                    "n_inner_folds_evaluated": len(entries),
                }
            )
        valid = [c for c in candidates if np.isfinite(c["score"])]
        best = max(valid, key=lambda c: c["score"]) if valid else None
        accept = bool(
            best is not None
            and best["mean_r2"] >= 0.80
            and best["min_r2"] >= 0.75
            and best["negative_rate_gap"] <= 0.08
        )
        selected = best["model"] if accept else "joint_empirical_marginal"
        if accept:
            choice[str(names[j])] = selected
        for c in candidates:
            all_records.append(
                {
                    "outer_fold": fold,
                    "feature": str(names[j]),
                    "candidate_model": c["model"],
                    "selected_candidate": bool(best is not None and c["model"] == best["model"]),
                    "selected_model": selected,
                    "selected_for_reconstruction": bool(accept and c["model"] == selected),
                    "mean_inner_r2": c["mean_r2"],
                    "minimum_inner_fold_r2": c["min_r2"],
                    "mean_inner_rmse": c["mean_rmse"],
                    "actual_negative_rate": c["actual_negative_rate"],
                    "prediction_negative_rate": c["prediction_negative_rate"],
                    "negative_rate_gap": c["negative_rate_gap"],
                    "candidate_score": c["score"],
                    "inner_validation_n": c["inner_validation_n"],
                    "n_inner_folds_evaluated": c["n_inner_folds_evaluated"],
                    "outer_train_n": len(raw),
                    "outer_transfer_kappa": OUTER_TRANSFER_KAPPA,
                    "selection_scope": scope,
                    "selection_rule": rule,
                }
            )
    return choice, all_records


def _apply_selected_derived(x: np.ndarray, models: dict) -> np.ndarray:
    out = x.copy()
    for j, (model, predictors) in models.items():
        out[:, j] = model.predict(out[:, predictors])
    return out


def _scaled_w1(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> float:
    aa, bb = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(aa).all(axis=0) & np.isfinite(bb).all(axis=0)
    if not ok.any():
        return float("nan")
    n = max(len(aa), len(bb))
    q = np.linspace(0, 1, n)
    qa = np.quantile(aa[:, ok], q, axis=0)
    qb = np.quantile(bb[:, ok], q, axis=0)
    return float(np.mean(np.mean(np.abs(qa - qb), axis=0) / np.maximum(scale[ok], 1e-8)))


def _corr_rmse(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[1] < 2 or min(len(a), len(b)) < 3:
        return float("nan")
    za, zb = _normal_scores(a), _normal_scores(b)
    za -= za.mean(axis=0)
    zb -= zb.mean(axis=0)
    sa = np.sqrt(np.sum(za * za, axis=0))
    sb = np.sqrt(np.sum(zb * zb, axis=0))
    da = np.maximum(sa, 1e-12)
    db = np.maximum(sb, 1e-12)
    ca = (za.T @ za) / np.outer(da, da)
    cb = (zb.T @ zb) / np.outer(db, db)
    ca[sa < 1e-12, :] = np.nan
    ca[:, sa < 1e-12] = np.nan
    cb[sb < 1e-12, :] = np.nan
    cb[:, sb < 1e-12] = np.nan
    mask = np.triu(np.ones(ca.shape, bool), 1) & np.isfinite(ca) & np.isfinite(cb)
    return float(np.sqrt(np.mean((ca[mask] - cb[mask]) ** 2))) if mask.any() else float("nan")


def _nearest_metrics(g: np.ndarray, real: np.ndarray, scale: np.ndarray) -> dict:
    # Compute in chunks to keep peak memory bounded for p=231.
    gs = g / scale
    rs = real / scale
    dmins = []
    for lo in range(0, len(gs), 32):
        d = ((gs[lo : lo + 32, None, :] - rs[None, :, :]) ** 2).mean(axis=2)
        dmins.extend(np.sqrt(np.maximum(d.min(axis=1), 0)).tolist())
    nearest = np.asarray(dmins)
    uniq = len(np.unique(np.round(g, decimals=10), axis=0))
    return {
        "nearest_train_median": float(np.median(nearest)),
        "nearest_train_p05": float(np.quantile(nearest, 0.05)),
        "near_duplicate_rate": float(np.mean(nearest < 1e-5)),
        "unique_fraction": float(uniq / max(len(g), 1)),
    }


def _score(g: np.ndarray, real: np.ndarray, scale: np.ndarray) -> dict:
    return {
        "w1_scaled": _scaled_w1(g, real, scale),
        "corr_rmse": _corr_rmse(g, real),
        **_nearest_metrics(g, real, scale),
    }


def _inner_folds(styles: np.ndarray, seed: int):
    counts = pd.Series(styles).value_counts()
    n_splits = min(INNER_FOLDS, int(counts.min()))
    if n_splits < 2:
        return []
    return list(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            np.zeros(len(styles)), styles
        )
    )


# 使用内层划分选择协方差收缩参数。
def _select_kappa(
    x: np.ndarray, styles: np.ndarray, keep: np.ndarray, seed: int
) -> tuple[float, pd.DataFrame]:
    folds = _inner_folds(styles, seed)
    rows = []
    if not folds:
        return 5.0, pd.DataFrame(
            [{"kappa": 5.0, "score": np.nan, "note": "insufficient inner folds"}]
        )
    for kappa in KAPPA_GRID:
        vals = []
        corr_all = []
        for fi, (tr, va) in enumerate(folds):
            xt, med = _fit_imputer(x[tr])
            xv = np.where(np.isfinite(x[va]), x[va], med)
            model = EmpiricalCopula.fit(xt, styles[tr], keep, kappa)
            scale = _training_scale(xt)
            per_style = []
            for si, s in enumerate(sorted(set(styles[va].tolist()))):
                n = N_VALIDATION_GENERATION
                # Common random numbers: each kappa/style/fold uses identical
                # standard-normal draws to reduce Monte Carlo noise in tuning.
                rng = np.random.default_rng(seed + fi * 1009 + si * 7919)
                gsub = model.sample(s, n, rng)
                # Build complete feature matrices and reconstruct derived fields.
                g = np.tile(xt[:1], (n, 1))
                g[:, keep] = gsub
                real = xv[styles[va] == s]
                w = _scaled_w1(g, real, scale)
                cr = _corr_rmse(g, real)
                corr_all.append(cr)
                per_style.append(w + 0.25 * cr if np.isfinite(cr) else w)
            vals.append(float(np.mean(per_style)) if per_style else np.nan)
        corr_all = np.asarray(corr_all, float)
        rows.append(
            {
                "kappa": kappa,
                "score": float(np.nanmean(vals)),
                "fold_scores_json": json.dumps(vals),
                "corr_rmse_mean": float(np.nanmean(corr_all))
                if np.isfinite(corr_all).any()
                else np.nan,
                "corr_estimable_fraction": float(np.isfinite(corr_all).mean())
                if len(corr_all)
                else 0.0,
                "validation_generation_n": N_VALIDATION_GENERATION,
            }
        )
    table = pd.DataFrame(rows)
    best = float(table.loc[table.score.idxmin(), "kappa"])
    return best, table


def _metrics_row(fold, style, model_name, generated, real, scale, train):
    return {
        "fold": fold,
        "style": style,
        "model": model_name,
        "n_generated": len(generated),
        "n_real": len(real),
        "w1_scaled": _scaled_w1(generated, real, scale),
        "corr_rmse": _corr_rmse(generated, real),
        **_nearest_metrics(generated, train, scale),
    }


def _threshold_info(feature_names: np.ndarray) -> dict:
    path = TABLES / "feature_dictionary.csv"
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    if not {"field_name", "threshold"}.issubset(d.columns):
        return {}
    out = {}
    for _, row in d.iterrows():
        try:
            t = float(str(row["threshold"]).replace(",", ""))
        except (ValueError, TypeError):
            continue
        out[str(row.field_name)] = {
            "value": t,
            "unit": str(row.get("threshold_unit", "")),
            "feature_unit": str(row.get("unit", "")),
            "transform": str(row.get("transform", "")),
            "zero_floor_inferred": pd.to_numeric(
                row.get("zero_floor_inferred", np.nan), errors="coerce"
            ),
        }
    return out


def _find_feature(names: np.ndarray, wanted: str):
    exact = {str(n).lower(): i for i, n in enumerate(names)}
    if wanted.lower() in exact:
        return exact[wanted.lower()]
    key = "".join(c for c in wanted.lower() if c.isalnum())
    for i, name in enumerate(names):
        candidate = "".join(c for c in str(name).lower() if c.isalnum())
        if candidate == key:
            return i
    return None


def _sparse_mean_transfer(src: np.ndarray, tgt: np.ndarray, sparsity: float = 0.25) -> np.ndarray:
    """Mean-shift anchor followed by L1 proximal shrinkage for minimal change."""
    delta = tgt.mean(axis=0) - src.mean(axis=0)
    anchor_delta = 0.5 * delta
    move = np.sign(anchor_delta) * np.maximum(np.abs(anchor_delta) - sparsity, 0)
    return src + move


def _empirical_to_gaussian(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Monotone empirical marginal CDF followed by Gaussian inverse CDF."""
    ref = np.sort(np.asarray(reference, float), axis=0)
    vals = np.asarray(x, float)
    z = np.empty_like(vals)
    for j in range(vals.shape[1]):
        left = np.searchsorted(ref[:, j], vals[:, j], side="left")
        right = np.searchsorted(ref[:, j], vals[:, j], side="right")
        u = np.clip(((left + right) / 2) / len(ref), 1e-5, 1 - 1e-5)
        z[:, j] = ndtri(u)
    return z


def _gaussian_to_empirical(z: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.sort(np.asarray(reference, float), axis=0)
    u = np.clip(ndtr(np.asarray(z, float)), 0, 1)
    out = np.empty_like(z, dtype=float)
    for j in range(out.shape[1]):
        out[:, j] = np.quantile(ref[:, j], u[:, j], method="linear")
    return out


def _matrix_power_spd(a: np.ndarray, power: float) -> np.ndarray:
    a = (a + a.T) / 2
    vals, vecs = np.linalg.eigh(a)
    vals = np.maximum(vals, 1e-7)
    return (vecs * vals**power) @ vecs.T


# 用收缩协方差构造高斯最优传输锚点。
def _gaussian_ot_anchor(
    z_src: np.ndarray, z_tgt: np.ndarray, z_global: np.ndarray, kappa: float
) -> tuple[np.ndarray, dict]:
    """SPD Gaussian Brenier map with style covariance shrinkage toward global."""
    mu0 = z_global.mean(axis=0)
    c0 = _regularized_cov(z_global)

    def estimate(z):
        n = len(z)
        mu = (n * z.mean(axis=0) + kappa * mu0) / (n + kappa)
        cs = _regularized_cov(z)
        c = n / (n + kappa) * cs + kappa / (n + kappa) * c0
        return mu, (c + c.T) / 2 + 1e-6 * np.eye(c.shape[0])

    ms, cs = estimate(z_src)
    mt, ct = estimate(z_tgt)
    cs_h = _matrix_power_spd(cs, 0.5)
    cs_mh = _matrix_power_spd(cs, -0.5)
    middle = cs_h @ ct @ cs_h
    transport = cs_mh @ _matrix_power_spd(middle, 0.5) @ cs_mh
    transport = (transport + transport.T) / 2
    anchor = mt + (z_src - ms) @ transport.T
    return anchor, {
        "mu_source": ms,
        "mu_target": mt,
        "cov_source": cs,
        "cov_target": ct,
        "transport": transport,
    }


# 在潜空间中优化向锚点的稀疏移动。
def _sparse_latent_optimize(
    z_src: np.ndarray,
    z_anchor: np.ndarray,
    cov_target: np.ndarray,
    l1: float = 0.08,
    target_weight: float = 0.5,
    iterations: int = 180,
) -> tuple[np.ndarray, dict]:
    """FISTA-style proximal optimizer: minimal movement, L1 sparsity, target metric."""
    q = _matrix_power_spd(cov_target, -1.0)
    grad_hess = np.eye(q.shape[0]) + target_weight * q
    lipschitz = float(np.linalg.eigvalsh(grad_hess).max())
    step = 1 / max(lipschitz, 1e-8)
    x = z_anchor.copy()
    y = x.copy()
    momentum = 1.0
    for _ in range(iterations):
        grad = (y - z_src) + target_weight * ((y - z_anchor) @ q)
        v = y - step * grad
        delta = v - z_src
        x_new = z_src + np.sign(delta) * np.maximum(np.abs(delta) - step * l1, 0)
        momentum_new = (1 + math.sqrt(1 + 4 * momentum * momentum)) / 2
        y = x_new + ((momentum - 1) / momentum_new) * (x_new - x)
        if np.max(np.abs(x_new - x)) < 1e-6:
            x = x_new
            break
        x = x_new
        momentum = momentum_new
    return x, {
        "l1": l1,
        "target_weight": target_weight,
        "iterations": iterations,
        "step_size": step,
        "changed_fraction": float(np.mean(np.abs(x - z_src) > 1e-3)),
        "movement_l1": float(np.mean(np.abs(x - z_src))),
        "anchor_rmse": float(np.sqrt(np.mean((x - z_anchor) ** 2))),
    }


def _latent_target_distance(z: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    q = _matrix_power_spd(cov, -1.0)
    d = z - mu
    return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, q, d), 0))


def _raw_to_latent_bound(values: np.ndarray, marginal: np.ndarray) -> np.ndarray:
    marginal = np.sort(np.asarray(marginal, float))
    v = np.asarray(values, float)
    lo = np.searchsorted(marginal, v, side="left")
    hi = np.searchsorted(marginal, v, side="right")
    u = np.clip(((lo + hi) / 2) / max(len(marginal), 1), 1e-5, 1 - 1e-5)
    return ndtri(u)


def _model_to_physical(values: np.ndarray, transform: str, zero_floor: float | None):
    vals = np.asarray(values, float)
    verified = "verified" in transform.lower() and "log10(" in transform.lower()
    if not verified:
        nan = np.full(vals.shape, np.nan)
        return nan, nan.astype(bool), nan
    physical = np.power(10.0, vals)
    substituted = np.zeros(vals.shape, bool)
    upper = np.full(vals.shape, np.nan)
    if zero_floor is None or not np.isfinite(zero_floor) or zero_floor <= 0:
        return physical, substituted, upper
    # zero_floor_inferred estimates the half-minimum-positive replacement; it
    # is not an instrument-verified detection limit.
    floor_code = math.log10(zero_floor)
    substituted = np.isclose(vals, floor_code, rtol=0, atol=1e-6)
    physical = np.where(substituted, np.nan, physical)
    upper = np.where(substituted, 2 * zero_floor, np.nan)
    return physical, substituted, upper


def _source_measurement_audit_rows(
    source_original: np.ndarray,
    source_filled: np.ndarray,
    source_beers: np.ndarray,
    names: np.ndarray,
    medians: np.ndarray,
    imputation_scope: str,
    fold: int | None = None,
) -> list[dict]:
    """Describe observed versus imputed source values without changing constraints."""
    dictionary_path = TABLES / "feature_dictionary.csv"
    if dictionary_path.exists():
        dictionary = pd.read_csv(dictionary_path).set_index("field_name", drop=False)
    else:
        dictionary = pd.DataFrame()
    original = np.asarray(source_original, float)
    filled = np.asarray(source_filled, float)
    records = []
    for defect in DEFECTS:
        j = _find_feature(names, defect)
        if j is None:
            continue
        feature = str(names[j])
        missing = ~np.isfinite(original[:, j])
        meta = (
            dictionary.loc[feature] if not dictionary.empty and feature in dictionary.index else {}
        )
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]
        unit = str(meta.get("unit", "unknown")) if hasattr(meta, "get") else "unknown"
        transform = str(meta.get("transform", "unknown")) if hasattr(meta, "get") else "unknown"
        try:
            threshold = float(meta.get("threshold"))
        except (TypeError, ValueError):
            threshold = np.nan
        threshold_unit = (
            str(meta.get("threshold_unit", "unknown")) if hasattr(meta, "get") else "unknown"
        )
        floor = (
            pd.to_numeric(meta.get("zero_floor_inferred", np.nan), errors="coerce")
            if hasattr(meta, "get")
            else np.nan
        )
        verified_log = "verified" in transform.lower() and "log10(" in transform.lower()
        unit_known = bool(unit and unit.lower() not in {"unknown", "nan", "none"})
        floor_candidate = np.zeros(len(source_beers), bool)
        if verified_log and np.isfinite(floor) and floor > 0:
            floor_candidate = np.isclose(
                original[:, j], math.log10(float(floor)), rtol=0, atol=1e-6
            )
        comp = []
        for i in range(len(source_beers)):
            if missing[i]:
                comp.append(
                    "源观测缺失；约束仅以" + imputation_scope + "填补值为参照，真实源浓度未知"
                )
            elif floor_candidate[i]:
                comp.append(
                    "已验证log10且单位已知，但源值匹配推断的零值替代编码；真实浓度不精确可逆"
                )
            elif verified_log and unit_known:
                if not np.isfinite(floor) or floor <= 0:
                    comp.append(
                        "已验证log10且单位已知；按10^x换算，但缺少零值替代下限资料，无法识别删失候选"
                    )
                else:
                    comp.append("已验证log10且单位已知；可对非替代观测作模型尺度/物理尺度换算")
            else:
                comp.append("仅模型字段尺度可比；单位或变换未充分核实")
        for i, beer in enumerate(source_beers):
            records.append(
                {
                    "fold": fold,
                    "beer": beer,
                    "style": SOURCE_STYLE,
                    "defect": defect,
                    "feature": feature,
                    "source_original_value": float(original[i, j])
                    if np.isfinite(original[i, j])
                    else np.nan,
                    "filled_value": float(filled[i, j]),
                    "source_missing": bool(missing[i]),
                    "imputation_value": float(medians[j])
                    if missing[i] and np.isfinite(medians[j])
                    else np.nan,
                    "imputation_scope": imputation_scope
                    if missing[i]
                    else "observed_source_measurement",
                    "source_matches_inferred_zero_floor_code": bool(floor_candidate[i]),
                    "transform": transform,
                    "feature_unit": unit,
                    "threshold_physical": threshold,
                    "threshold_unit": threshold_unit,
                    "physical_comparability": comp[i],
                }
            )
    return records


# 对迁移结果执行化学字段及来源相关约束检查。
def _constrain_transfer(
    src: np.ndarray,
    moved: np.ndarray,
    names: np.ndarray,
    thresholds: dict,
    source_beers: np.ndarray,
    marginal_x: np.ndarray | None = None,
    source_original: np.ndarray | None = None,
    imputation_median: np.ndarray | None = None,
    imputation_scope: str = "unspecified imputation",
):
    strict = moved.copy()
    slack = moved.copy()
    detail = []
    observed = (
        np.asarray(source_original, float)
        if source_original is not None
        else np.asarray(src, float)
    )
    med = (
        np.asarray(imputation_median, float)
        if imputation_median is not None
        else np.full(src.shape[1], np.nan)
    )
    for defect in DEFECTS:
        j = _find_feature(names, defect)
        if j is None:
            detail.append(
                {
                    "defect": defect,
                    "feature": None,
                    "status": "feature_missing",
                    "source_was_missing": [None] * len(src),
                    "constraint_source_basis": ["feature_missing"] * len(src),
                    "source_imputation_value": [None] * len(src),
                }
            )
            continue
        source_missing = ~np.isfinite(observed[:, j])
        source_basis = [
            f"{imputation_scope}_imputed_source_value" if m else "observed_source_measurement"
            for m in source_missing
        ]
        source_fill = [float(med[j]) if m and np.isfinite(med[j]) else None for m in source_missing]
        measurement_fields = {
            "source_was_missing": source_missing.tolist(),
            "constraint_source_basis": source_basis,
            "source_imputation_value": source_fill,
            "constraint_source_scope": imputation_scope,
        }
        strict[:, j] = np.minimum(strict[:, j], src[:, j])
        ti = thresholds.get(str(names[j]))
        # Only enforce an absolute cap when units are explicitly aligned and the
        # dictionary says that X_raw is in the same feature unit.
        tr = str(ti["transform"]).strip().lower() if ti else ""
        log_verified = "verified" in tr and "log10(" in tr
        identity = tr in ("", "none", "identity", "raw", "linear")
        matched = bool(
            ti
            and ti["unit"]
            and ti["feature_unit"]
            and ti["unit"].strip().lower() == ti["feature_unit"].strip().lower()
            and (identity or log_verified)
        )
        cap = float(ti["value"]) if matched else None
        if cap is not None and log_verified:
            cap = math.log10(cap) if cap > 0 else None
        if cap is not None:
            slack[:, j] = np.minimum(slack[:, j], np.maximum(src[:, j], cap))
            src_ex = np.maximum(src[:, j] - cap, 0)
            new_ex = np.maximum(slack[:, j] - cap, 0)
            ph_t = float(ti["value"])
            tr_text = str(ti["transform"])
            floor = pd.to_numeric(ti.get("zero_floor_inferred", np.nan), errors="coerce")
            floor = None if pd.isna(floor) else float(floor)
            src_ph, src_sub, src_upper = _model_to_physical(src[:, j], tr_text, floor)
            new_ph, new_sub, new_upper = _model_to_physical(slack[:, j], tr_text, floor)
            src_oav = src_ph / ph_t
            new_oav = new_ph / ph_t
            src_oav_ex = np.maximum(src_oav - 1, 0)
            new_oav_ex = np.maximum(new_oav - 1, 0)
            oav_valid = np.isfinite(src_oav_ex) & np.isfinite(new_oav_ex)
            oav_checks = [
                bool(new_oav_ex[i] <= src_oav_ex[i] + 1e-10) if oav_valid[i] else None
                for i in range(len(src))
            ]
            src_upper_oav = src_upper / ph_t
            new_upper_oav = new_upper / ph_t
            src_risk = np.where(src_sub, np.maximum(src_upper_oav - 1, 0), src_oav_ex)
            new_risk = np.where(new_sub, np.maximum(new_upper_oav - 1, 0), new_oav_ex)
            risk_valid = np.isfinite(src_risk) & np.isfinite(new_risk)
            risk_checks = [
                bool(new_risk[i] <= src_risk[i] + 1e-10) if risk_valid[i] else None
                for i in range(len(src))
            ]
            latent_bound = (
                _raw_to_latent_bound(np.full(len(src), cap), marginal_x[:, j])
                if marginal_x is not None
                else np.full(len(src), np.nan)
            )
            detail.append(
                {
                    "beer": source_beers.tolist(),
                    "defect": defect,
                    "feature": str(names[j]),
                    **measurement_fields,
                    "threshold_model_scale": cap,
                    "model_scale_name": "log10(raw concentration)"
                    if log_verified
                    else "raw field scale",
                    "threshold_physical": ph_t,
                    "threshold_physical_unit": ti["unit"],
                    "source_model_value": src[:, j].tolist(),
                    "strict_model_value": strict[:, j].tolist(),
                    "nonincrease_model_value": slack[:, j].tolist(),
                    "source_physical_estimate": src_ph.tolist(),
                    "after_physical_estimate": new_ph.tolist(),
                    "source_substitution_candidate": src_sub.tolist(),
                    "after_substitution_candidate": new_sub.tolist(),
                    "inferred_half_minimum_positive": floor,
                    "substitution_upper_sensitivity_assumption": "2 x inferred half-minimum-positive; not a measured LOD",
                    "source_concentration_upper_sensitivity": src_upper.tolist(),
                    "after_concentration_upper_sensitivity": new_upper.tolist(),
                    "source_oav": src_oav.tolist(),
                    "after_oav": new_oav.tolist(),
                    "source_oav_exceedance": src_oav_ex.tolist(),
                    "after_oav_exceedance": new_oav_ex.tolist(),
                    "source_oav_exceedance_upper_sensitivity": np.maximum(
                        src_upper_oav - 1, 0
                    ).tolist(),
                    "after_oav_exceedance_upper_sensitivity": np.maximum(
                        new_upper_oav - 1, 0
                    ).tolist(),
                    "conservative_oav_risk_nonworse_sensitivity": risk_checks,
                    "latent_threshold_upper_bound": latent_bound.tolist(),
                    "strict_no_increase": (strict[:, j] <= src[:, j] + 1e-10).tolist(),
                    "exceedance_source": src_ex.tolist(),
                    "exceedance_after": new_ex.tolist(),
                    "exceedance_not_worse": (new_ex <= src_ex + 1e-10).tolist(),
                    "physical_oav_exceedance_not_worse": oav_checks,
                    "physical_oav_comparable_count": int(oav_valid.sum()),
                    "threshold_status": "unit_verified",
                }
            )
        else:
            slack[:, j] = np.minimum(slack[:, j], src[:, j])
            detail.append(
                {
                    "beer": source_beers.tolist(),
                    "defect": defect,
                    "feature": str(names[j]),
                    **measurement_fields,
                    "threshold": None,
                    "threshold_status": "unknown_or_transformed; strict rule only",
                    "source_model_value": src[:, j].tolist(),
                    "strict_model_value": strict[:, j].tolist(),
                    "nonincrease_model_value": slack[:, j].tolist(),
                    "strict_no_increase": (strict[:, j] <= src[:, j] + 1e-10).tolist(),
                }
            )
    return strict, slack, detail


def _prediction_raw(predictor, matrix: np.ndarray) -> np.ndarray:
    result = predictor.predict(matrix)
    if isinstance(result, dict):
        return np.asarray(result.get("raw", result.get("z")), float)
    return np.asarray(result, float)


def _prediction_bundle(predictor, matrix: np.ndarray) -> dict:
    result = predictor.predict(matrix)
    if isinstance(result, dict):
        return {str(k): np.asarray(v) for k, v in result.items()}
    return {"raw": np.asarray(result)}


def _prediction_guard(predictor, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    return _prediction_guard_from_bundle(_prediction_bundle(predictor, matrix))


# 读取预测值及可用的上界，标记是否具备区间信息。
def _prediction_guard_from_bundle(bundle: dict) -> tuple[np.ndarray, np.ndarray, bool]:
    raw = np.asarray(bundle.get("raw", bundle.get("z")), float)
    for key in ("raw_upper", "raw_interval_upper", "upper_raw", "raw_ci_upper"):
        if key in bundle:
            return raw, np.asarray(bundle[key], float), True
    for key in ("raw_interval", "raw_ci", "interval_raw"):
        if (
            key in bundle
            and np.asarray(bundle[key]).ndim == 3
            and np.asarray(bundle[key]).shape[-1] >= 2
        ):
            return raw, np.asarray(bundle[key], float)[..., -1], True
    return raw, raw.copy(), False


def _append_prediction_columns(
    frame: pd.DataFrame, prefix: str, bundle: dict, target_names: np.ndarray
) -> pd.DataFrame:
    out = frame.copy()
    n = len(frame)
    for key, val in bundle.items():
        arr = np.asarray(val)
        if arr.ndim == 2 and arr.shape == (n, len(target_names)):
            for j, name in enumerate(target_names):
                out[f"{prefix}{key}_{name}"] = arr[:, j]
        elif arr.ndim == 3 and arr.shape[:2] == (n, len(target_names)) and arr.shape[2] >= 2:
            for j, name in enumerate(target_names):
                out[f"{prefix}{key}_lower_{name}"] = arr[:, j, 0]
                out[f"{prefix}{key}_upper_{name}"] = arr[:, j, -1]
    return out


# 检查预测感官风险并限制迁移结果。
def _protect_sensory_proxies(
    src: np.ndarray,
    candidate: np.ndarray,
    predictor,
    target_names: np.ndarray,
    feature_names: np.ndarray,
    derived_keep: np.ndarray,
    derived_models: dict,
) -> tuple[np.ndarray, list[dict]]:
    """Protect each row on both Q1 means and upper guards; preserve source fallbacks exactly."""
    ids = [
        i
        for i, name in enumerate(target_names)
        if str(name).lower() in {x.lower() for x in SENSORY_DEFECTS}
    ]
    if not ids:
        return candidate, [{"status": "sensory_targets_not_found"}]
    src_bundle = _prediction_bundle(predictor, src)
    src_mean = np.asarray(src_bundle.get("raw", src_bundle.get("z")), float)
    _, src_guard, has_interval = _prediction_guard_from_bundle(src_bundle)
    n = len(src)
    out = src.copy()
    rows = []
    alphas = np.linspace(0, 1, 41)
    n_alpha = len(alphas)
    trial_cube = src[:, None, :] + alphas[None, :, None] * (candidate - src)[:, None, :]
    trials = _apply_selected_derived(trial_cube.reshape(n * n_alpha, src.shape[1]), derived_models)
    trial_cube = trials.reshape(n, n_alpha, src.shape[1])
    # Alpha zero is the untouched source spectrum, including its measured
    # aggregate fields; never let a reconstruction alter the fallback anchor.
    trial_cube[:, 0, :] = src
    trial_bundle = _prediction_bundle(predictor, trial_cube.reshape(n * n_alpha, src.shape[1]))
    trial_mean = np.asarray(trial_bundle.get("raw", trial_bundle.get("z")), float).reshape(
        n, n_alpha, -1
    )
    _, trial_guard, trial_interval = _prediction_guard_from_bundle(trial_bundle)
    trial_guard = trial_guard.reshape(n, n_alpha, -1)
    raw_ok = trial_mean[:, :, ids] <= src_mean[:, None, ids] + 1e-10
    upper_ok = trial_guard[:, :, ids] <= src_guard[:, None, ids] + 1e-10
    feasible = np.all(raw_ok & upper_ok, axis=2)
    selected_alpha = np.zeros(n)
    grid_failed = np.zeros(n, bool)
    for i in range(n):
        feasible_ids = np.where(feasible[i])[0]
        grid_failed[i] = len(feasible_ids) == 0
        selected_alpha[i] = alphas[feasible_ids[-1]] if len(feasible_ids) else 0.0
    positive = selected_alpha > 0
    derived_applied = np.zeros(n, bool)
    if positive.any():
        out[positive] = src[positive] + selected_alpha[positive, None] * (
            candidate[positive] - src[positive]
        )
        out[positive] = _apply_selected_derived(out[positive], derived_models)
        derived_applied[positive] = bool(derived_models)
    chosen_alpha = selected_alpha.copy()
    final_bundle = _prediction_bundle(predictor, out)
    final_mean = np.asarray(final_bundle.get("raw", final_bundle.get("z")), float)
    _, final_guard, final_interval = _prediction_guard_from_bundle(final_bundle)
    raw_nonincrease = np.all(final_mean[:, ids] <= src_mean[:, ids] + 1e-8, axis=1)
    upper_nonincrease = np.all(final_guard[:, ids] <= src_guard[:, ids] + 1e-8, axis=1)
    rollback = positive & ~(raw_nonincrease & upper_nonincrease)
    if rollback.any():
        out[rollback] = src[rollback]
        derived_applied[rollback] = False
        selected_alpha[rollback] = 0.0
    fallback = grid_failed | (selected_alpha == 0) | rollback
    if rollback.any():
        # Re-predict the restored rows; this verifies that they are exactly the
        # source baseline and that no post-rollback reconstruction slipped in.
        final_bundle = _prediction_bundle(predictor, out)
        final_mean = np.asarray(final_bundle.get("raw", final_bundle.get("z")), float)
        _, final_guard, final_interval = _prediction_guard_from_bundle(final_bundle)
    fallback_idx = np.where(fallback)[0]
    exact_fallback_by_row = np.zeros(n, bool)
    if len(fallback_idx):
        exact_fallback_by_row[fallback_idx] = np.all(
            np.isclose(out[fallback_idx], src[fallback_idx], rtol=0, atol=0, equal_nan=True), axis=1
        )
    if fallback.any() and not exact_fallback_by_row[fallback].all():
        raise AssertionError("Sensory-proxy fallback changed the measured/imputed source spectrum")
    if fallback.any():
        if not np.allclose(
            final_mean[fallback][:, ids], src_mean[fallback][:, ids], rtol=0, atol=1e-8
        ):
            raise AssertionError("Re-predicted source fallback changed Q1 raw means")
        if not np.allclose(
            final_guard[fallback][:, ids], src_guard[fallback][:, ids], rtol=0, atol=1e-8
        ):
            raise AssertionError("Re-predicted source fallback changed Q1 upper guards")
    for i in range(n):
        for j in ids:
            raw_ok_final = bool(final_mean[i, j] <= src_mean[i, j] + 1e-8)
            upper_ok_final = bool(final_guard[i, j] <= src_guard[i, j] + 1e-8)
            rollback_reason = (
                "no_feasible_alpha; returned exact source"
                if grid_failed[i]
                else "final_mean_or_upper_check_failed; rolled back exact source"
                if rollback[i]
                else "alpha_zero_source_selected"
                if selected_alpha[i] == 0
                else ""
            )
            rows.append(
                {
                    "beer_row": int(i),
                    "defect": str(target_names[j]),
                    "source_prediction": float(src_mean[i, j]),
                    "after_prediction": float(final_mean[i, j]),
                    "actual_delta": float(final_mean[i, j] - src_mean[i, j]),
                    "source_guard_upper": float(src_guard[i, j]),
                    "after_guard_upper": float(final_guard[i, j]),
                    "raw_nonincrease": raw_ok_final,
                    "upper_nonincrease": upper_ok_final,
                    "nonincrease": bool(raw_ok_final and upper_ok_final),
                    "grid_alpha": float(selected_alpha[i]),
                    "grid_candidate_alpha": float(chosen_alpha[i]),
                    "grid_search_failed": bool(grid_failed[i]),
                    "final_rollback": bool(rollback[i]),
                    "rollback_reason": rollback_reason,
                    "derived_rebuild_applied": bool(derived_applied[i]),
                    "fallback_to_source": bool(fallback[i]),
                    "fallback_source_exact": bool(exact_fallback_by_row[i]),
                    "final_check_pass": bool(raw_ok_final and upper_ok_final),
                    "interval_aware": bool(has_interval and final_interval),
                    "proxy_only": True,
                }
            )
    return out, rows


def _figures(
    validation: pd.DataFrame,
    generated: pd.DataFrame,
    migration: pd.DataFrame,
    sensitivity: pd.DataFrame,
    constraints: pd.DataFrame,
    real_data: pd.DataFrame,
    kappa_tuning: pd.DataFrame,
):
    import matplotlib.pyplot as plt

    try:
        from common import set_style, savefig

        set_style()
        save = savefig
    except Exception:
        plt.style.use("seaborn-v0_8-whitegrid")

        def save(fig, name):
            FIGURES.mkdir(parents=True, exist_ok=True)
            fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
            fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
            fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")

    FIGURES.mkdir(parents=True, exist_ok=True)
    models = list(validation.model.unique())
    # 23: distribution-fit score by model.
    fig, ax = plt.subplots(figsize=(8, 4.8))
    validation.boxplot(column="w1_scaled", by="model", ax=ax, grid=False)
    nrows = int(validation.groupby("model").size().min()) if len(validation) else 0
    nlo = int(validation.n_real.min()) if len(validation) else 0
    nhi = int(validation.n_real.max()) if len(validation) else 0
    ax.set_yscale("log")
    ax.set_title(f"外层留出：标准化边缘W1（对数轴；每箱{nrows}个风格×折，单格测试n={nlo}–{nhi}）")
    ax.set_xlabel("生成模型")
    ax.set_ylabel("按训练折稳健尺度标准化的W1")
    fig.suptitle("")
    fig.tight_layout()
    save(fig, "fig23_q3_outer_w1")
    plt.close(fig)
    # 24: model-wise correlation preservation.
    fig, ax = plt.subplots(figsize=(8, 4.8))
    validation.boxplot(column="corr_rmse", by="model", ax=ax, grid=False)
    corr_counts = validation.groupby("model").corr_rmse.count()
    corr_n = int(corr_counts.min()) if len(corr_counts) else 0
    ax.set_title(f"外层留出：Spearman相关结构误差（仅测试n≥3可估；{corr_n}/{nrows}格）")
    ax.set_xlabel("生成模型")
    ax.set_ylabel("相关矩阵 RMSE")
    fig.suptitle("")
    fig.tight_layout()
    save(fig, "fig24_q3_corr_preservation")
    plt.close(fig)
    # 25: diversity and nearest-neighbor support.
    g = validation.groupby("model")[
        ["nearest_train_median", "unique_fraction", "near_duplicate_rate"]
    ].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    g.nearest_train_median.plot.bar(ax=axes[0], color="#24557A")
    axes[0].set_title("到训练样本的最近邻距离")
    axes[0].set_ylabel("标准化 RMS 距离")
    g.unique_fraction.plot.bar(ax=axes[1], color="#299C95")
    axes[1].set_title("唯一生成样本比例")
    axes[1].set_ylim(0, 1)
    fig.suptitle(
        f"外层多样性对照（每模型{nrows}个风格×折单元，每单元生成{N_VALIDATION_GENERATION}条）"
    )
    fig.tight_layout()
    save(fig, "fig25_q3_diversity")
    plt.close(fig)
    # 26: fold/style comparisons, no 3-D.
    p = validation.pivot_table(index="style", columns="model", values="w1_scaled", aggfunc="mean")
    n_by_style = validation.groupby("style").n_real.sum()
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(p.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(p.columns)), p.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(p.index)), [f"{s} (n={int(n_by_style.get(s, 0))})" for s in p.index])
    ax.set_title("各风格外层 W1 对照；y轴为该风格外层测试总数")
    fig.colorbar(im, ax=ax, label="标准化 W1")
    fig.tight_layout()
    save(fig, "fig26_q3_style_comparison")
    plt.close(fig)
    # 27: show the actual inner-CV tuning scores, not full-data sensitivity scores.
    if not kappa_tuning.empty:
        kt = kappa_tuning.sort_values("kappa")
        vals = []
        errs = []
        for _, row in kt.iterrows():
            foldvals = np.asarray(json.loads(row.get("fold_scores_json", "[]")), float)
            vals.append(float(row.score))
            errs.append(
                float(np.nanstd(foldvals, ddof=1)) if np.isfinite(foldvals).sum() > 1 else 0.0
            )
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.errorbar(kt.kappa, vals, yerr=errs, fmt="o-", capsize=3)
        ax.set_xlabel("协方差/均值收缩强度 κ（先验等效样本数）")
        ax.set_ylabel("内层验证损失均值（误差线为折间SD）")
        ax.set_title("κ 的内层交叉验证选择")
        fig.tight_layout()
        save(fig, "fig27_q3_kappa")
        plt.close(fig)
    # 28: compare generated and observed margins for defect-relevant compounds.
    cols = [
        c for c in ["DMS", "X2.3.butanedione", "X4VG", "X.E..2.nonenal"] if c in generated.columns
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    colors = {s: c for s, c in zip(GEN_STYLES, ["#24557A", "#299C95", "#D9A441"])}
    for ax, c in zip(axes.flat, cols):
        for s in GEN_STYLES:
            rr = real_data.loc[real_data["style"] == s, c].to_numpy(float)
            gg = generated.loc[generated["style"] == s, c].to_numpy(float)
            rr = rr[np.isfinite(rr)]
            gg = gg[np.isfinite(gg)]
            if not len(rr) or not len(gg):
                continue
            pooled = np.r_[rr, gg]
            if np.nanmin(pooled) == np.nanmax(pooled):
                edges = np.linspace(float(pooled[0]) - 0.5, float(pooled[0]) + 0.5, 21)
            else:
                edges = np.histogram_bin_edges(pooled, bins=20)
            ax.hist(
                rr,
                bins=edges,
                density=True,
                histtype="step",
                linewidth=1.5,
                color=colors[s],
                label=f"{s} 实测(n={len(rr)})",
            )
            ax.hist(
                gg,
                bins=edges,
                density=True,
                histtype="step",
                linewidth=1.4,
                linestyle="--",
                color=colors[s],
                label=f"{s} 生成(n={len(gg)})",
            )
        ax.set_title(str(c))
        ax.set_ylabel("密度")
        ax.set_xlabel("附件字段尺度；不同字段变换未统一")
    axes.flat[0].legend(fontsize=7, ncol=2)
    fig.suptitle("缺陷相关化合物：观测与生成边缘分布")
    fig.tight_layout()
    save(fig, "fig28_q3_marginals")
    plt.close(fig)
    # 29: transfer movement distribution.
    if not migration.empty:
        vals = migration["delta_in_pooled_iqr"].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for method, g in migration.groupby("method"):
            ax.hist(
                g.delta_in_pooled_iqr,
                bins=50,
                density=True,
                histtype="step",
                linewidth=1.4,
                label=method,
            )
        ax.set_xlabel("迁移改变量 / 全样本边缘稳健尺度")
        ax.set_ylabel("密度")
        ax.set_title(f"稀疏OT与均值平移改变量（每方法{len(migration.beer.unique())}源酒×231字段）")
        ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig, "fig29_q3_transfer_delta")
        plt.close(fig)
    # 30: constraint audit counts.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not constraints.empty and "pass" in constraints:
        c = constraints.copy()
        c["status"] = c["pass"].map({True: "通过", False: "失败"}).fillna("待Q1验证")
        method_labels = {
            "gaussian_ot_anchor": "OT锚点",
            "gaussian_ot_sparse": "OT稀疏",
            "mean_shift_baseline": "均值基线",
        }
        variant_labels = {"strict_nonincrease": "严格不增", "exceedance_nonincrease": "超阈不增"}
        c["group"] = (
            c["method"].map(method_labels).fillna(c["method"].astype(str))
            + "\n"
            + c["variant"].map(variant_labels).fillna(c["variant"].astype(str))
        )
        tab = c.groupby(["group", "status"]).n_source.sum().unstack(fill_value=0)
        for col in ("通过", "失败", "待Q1验证"):
            if col not in tab:
                tab[col] = 0
        tab[["通过", "失败", "待Q1验证"]].plot.bar(
            ax=ax, stacked=True, color=["#299C95", "#C46A5A", "#9BA8AE"]
        )
        ax.legend(title="核验状态", fontsize=8)
    else:
        ax.text(0.5, 0.5, "约束明细见 q3_constraint_details.json", ha="center", va="center")
    ax.set_title("迁移约束逐项核验")
    ax.set_ylabel("源酒×缺陷核验项总数（求和 n_source）")
    ax.set_xlabel("迁移方法与约束口径")
    ax.tick_params(axis="x", labelrotation=0)
    fig.tight_layout()
    save(fig, "fig30_q3_constraints")
    plt.close(fig)


# 在对应外层折和预测器上验证迁移代理指标。
def _outer_migration_proxy_validation(
    X, styles, beers, names, targets, split_pairs, thresholds, seed
):
    """Use fold-local aggregate selection and the matching Q1 outer-fold predictor."""
    import joblib

    status = []
    chem_rows = []
    sensory_rows = []
    derived_selection_rows = []
    outer_measurement_rows = []
    _, all_derived = _derived_spec(names)
    all_internal = _role_indices(names, "internal_standard")
    for fold, (tr, te) in enumerate(split_pairs):
        xtr, med = _fit_imputer(X[tr])
        xte = np.where(np.isfinite(X[te]), X[te], med)
        fold_rebuild_choice, selection_rows = _select_outer_derived_rebuilders(
            X[tr], names, all_derived, all_internal, fold, seed
        )
        derived_selection_rows.extend(selection_rows)
        source_test = np.where(styles[te] == SOURCE_STYLE)[0]
        source_beers = beers[te[source_test]]
        source_original = X[te[source_test]]
        source_x = xte[source_test]
        outer_measurement_rows.extend(
            _source_measurement_audit_rows(
                source_original,
                source_x,
                source_beers,
                names,
                med,
                f"outer_fold_{fold}_train_median",
                fold=fold,
            )
        )
        model_path = ARTIFACTS / f"q1_outer{fold}.joblib"
        if not model_path.exists():
            status.append(
                {
                    "fold": fold,
                    "status": "pending",
                    "reason": "matching q1_outer predictor absent",
                    "expected_path": str(model_path),
                    "outer_transfer_kappa": OUTER_TRANSFER_KAPPA,
                }
            )
            continue
        pred_model = joblib.load(model_path)
        train_styles = styles[tr]
        if not len(source_test):
            status.append(
                {
                    "fold": fold,
                    "status": "no_source_test_rows",
                    "predictor": model_path.name,
                    "outer_transfer_kappa": OUTER_TRANSFER_KAPPA,
                }
            )
            continue
        isrc = np.where(train_styles == SOURCE_STYLE)[0]
        itgt = np.where(train_styles == TARGET_STYLE)[0]
        if not len(isrc) or not len(itgt):
            status.append(
                {
                    "fold": fold,
                    "status": "missing_train_style",
                    "predictor": model_path.name,
                    "outer_transfer_kappa": OUTER_TRANSFER_KAPPA,
                }
            )
            continue
        internal_idx = np.asarray(_role_indices(names, "internal_standard"), int)
        transfer_idx = np.asarray(
            [i for i in range(len(names)) if i not in set(internal_idx.tolist())], int
        )
        xref = xtr[:, transfer_idx]
        ztr = _empirical_to_gaussian(xref, xref)
        ztest = _empirical_to_gaussian(xte[source_test][:, transfer_idx], xref)
        zanchor_train, params = _gaussian_ot_anchor(ztr[isrc], ztr[itgt], ztr, OUTER_TRANSFER_KAPPA)
        transport = params["transport"]
        zanchor = params["mu_target"] + (ztest - params["mu_source"]) @ transport.T
        zopt, _ = _sparse_latent_optimize(
            ztest,
            zanchor,
            params["cov_target"],
            l1=TRANSFER_L1,
            target_weight=TRANSFER_TARGET_WEIGHT,
            iterations=TRANSFER_ITERATIONS,
        )
        ot_sub = _gaussian_to_empirical(zopt, xref)
        ot_full = xte[source_test].copy()
        ot_full[:, transfer_idx] = ot_sub
        mean_full = _sparse_mean_transfer(xte[source_test], xtr[itgt])
        if len(internal_idx):
            mean_full[:, internal_idx] = xte[source_test][:, internal_idx]
        options = {"gaussian_ot_sparse": ot_full, "mean_shift_baseline": mean_full}
        derived_models = _fit_selected_derived(
            xtr, names, sorted(set(all_derived + all_internal)), fold_rebuild_choice
        )
        source_beers = beers[te[source_test]]
        source_x = xte[source_test]
        senses = {str(n).lower(): i for i, n in enumerate(targets)}
        for method, cand in options.items():
            cand = _apply_selected_derived(cand, derived_models)
            strict, slack, details = _constrain_transfer(
                source_x,
                cand,
                names,
                thresholds,
                source_beers,
                marginal_x=xtr,
                source_original=source_original,
                imputation_median=med,
                imputation_scope=f"outer_fold_{fold}_train",
            )
            strict = _apply_selected_derived(strict, derived_models)
            slack = _apply_selected_derived(slack, derived_models)
            for variant, mat in (("strict_nonincrease", strict), ("exceedance_nonincrease", slack)):
                mat, proxy = _protect_sensory_proxies(
                    source_x, mat, pred_model, targets, names, np.arange(X.shape[1]), derived_models
                )
                for i, beer in enumerate(source_beers):
                    chem_rows.append(
                        {
                            "fold": fold,
                            "predictor": model_path.name,
                            "beer": beer,
                            "style": SOURCE_STYLE,
                            "method": method,
                            "variant": variant,
                            **dict(zip(names, mat[i])),
                        }
                    )
                    source_bundle = _prediction_bundle(pred_model, source_x[i : i + 1])
                    after_bundle = _prediction_bundle(pred_model, mat[i : i + 1])
                    raw_s = np.asarray(source_bundle.get("raw", source_bundle.get("z")), float)[0]
                    raw_m = np.asarray(after_bundle.get("raw", after_bundle.get("z")), float)[0]
                    _, upper_s, has_ci_s = _prediction_guard_from_bundle(source_bundle)
                    _, upper_m, has_ci_m = _prediction_guard_from_bundle(after_bundle)
                    upper_s = upper_s[0]
                    upper_m = upper_m[0]
                    for defect in SENSORY_DEFECTS:
                        if defect.lower() not in senses:
                            continue
                        j = senses[defect.lower()]
                        proxy_row = next(
                            (
                                r
                                for r in proxy
                                if r.get("beer_row") == i
                                and str(r.get("defect", "")).lower() == str(targets[j]).lower()
                            ),
                            {},
                        )
                        raw_nonincrease = bool(raw_m[j] <= raw_s[j] + 1e-8)
                        upper_nonincrease = bool(upper_m[j] <= upper_s[j] + 1e-8)
                        row = {
                            "fold": fold,
                            "predictor": model_path.name,
                            "beer": beer,
                            "method": method,
                            "variant": variant,
                            "defect": targets[j],
                            "source_prediction": float(raw_s[j]),
                            "after_prediction": float(raw_m[j]),
                            "prediction_change": float(raw_m[j] - raw_s[j]),
                            "actual_delta": float(raw_m[j] - raw_s[j]),
                            "source_guard_upper": float(upper_s[j]),
                            "after_guard_upper": float(upper_m[j]),
                            "raw_nonincrease": raw_nonincrease,
                            "upper_nonincrease": upper_nonincrease,
                            "no_increase": bool(raw_nonincrease and upper_nonincrease),
                            "grid_search_failed": proxy_row.get("grid_search_failed"),
                            "final_rollback": proxy_row.get("final_rollback"),
                            "fallback_to_source": proxy_row.get("fallback_to_source"),
                            "derived_rebuild_applied": proxy_row.get("derived_rebuild_applied"),
                            "final_check_pass": proxy_row.get("final_check_pass"),
                            "interval_aware": bool(has_ci_s and has_ci_m),
                            "proxy": "Q1 outer-fold predictor counterfactual; not observed sensory assay",
                        }
                        sensory_rows.append(row)
        status.append(
            {
                "fold": fold,
                "status": "completed",
                "predictor": model_path.name,
                "n_test_source": len(source_test),
                "outer_test_indices": te[source_test].tolist(),
                "outer_transfer_kappa": OUTER_TRANSFER_KAPPA,
            }
        )
    pd.DataFrame(chem_rows).to_csv(ARTIFACTS / "q3_migration_outer.csv", index=False)
    pd.DataFrame(sensory_rows).to_csv(ARTIFACTS / "q3_migration_outer_sensory.csv", index=False)
    pd.DataFrame(derived_selection_rows).to_csv(
        ARTIFACTS / "q3_migration_outer_derived_selection.csv", index=False
    )
    source_audit_columns = [
        "fold",
        "beer",
        "style",
        "defect",
        "feature",
        "source_original_value",
        "filled_value",
        "source_missing",
        "imputation_value",
        "imputation_scope",
        "source_matches_inferred_zero_floor_code",
        "transform",
        "feature_unit",
        "threshold_physical",
        "threshold_unit",
        "physical_comparability",
    ]
    pd.DataFrame(outer_measurement_rows, columns=source_audit_columns).to_csv(
        ARTIFACTS / "q3_migration_outer_source_measurement_audit.csv", index=False
    )
    (ARTIFACTS / "q3_migration_outer_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _label_key(value) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def _write_key_compound_explanation(
    names: np.ndarray | None = None, targets: np.ndarray | None = None
) -> dict:
    """Join Q2 stable Top-3, Q3 source-beer changes, and Q1 design predictions.

    This table is explicitly interpretive and associational. It does not imply
    that a Q2 compound causes a Q1 sensory change. Missing Q2/Q1 artifacts create
    a pending marker and an empty schema table rather than partial/fabricated rows.
    """
    q2_path = TABLES / "q2" / "q2_top3_50x3.csv"
    q3_path = ARTIFACTS / "q3_migration.csv"
    predictor_path = ARTIFACTS / "q1_predictor.joblib"
    out_path = ARTIFACTS / "q3_migration_key_compounds.csv"
    status_path = ARTIFACTS / "q3_migration_key_compounds_status.json"
    empty_cols = [
        "target",
        "rank_shap_oof",
        "feature",
        "compound",
        "module",
        "bootstrap_top3_frequency",
        "bootstrap_median_rank",
        "mean_abs_shap",
        "outer_R2_style_adjusted",
        "q2_source",
        "q2_origin",
        "q2_unit",
        "q2_sensory_threshold",
        "beer",
        "method",
        "variant",
        "source_value",
        "after_value",
        "delta_raw",
        "delta_training_scale",
        "q1_target_matched",
        "q1_source_raw",
        "q1_after_raw",
        "q1_delta_raw",
        "q1_source_z",
        "q1_after_z",
        "q1_delta_z",
        "q1_source_grade",
        "q1_after_grade",
        "q1_source_raw_lower",
        "q1_source_raw_upper",
        "q1_after_raw_lower",
        "q1_after_raw_upper",
        "interpretation",
    ]
    missing = [str(p) for p in (q2_path, q3_path, predictor_path) if not p.exists()]
    if missing:
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        status = {
            "status": "pending",
            "missing_inputs": missing,
            "reason": "Wait for final Q2 Top-3 table, Q3 migration table, and full Q1 predictor; no partial join was invented.",
        }
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    q2 = pd.read_csv(q2_path)
    mig = pd.read_csv(q3_path)
    required = {"target", "feature", "bootstrap_top3_frequency"}
    if not required.issubset(q2.columns):
        status = {
            "status": "pending",
            "reason": "Q2 table schema mismatch",
            "required_columns": sorted(required),
            "actual_columns": q2.columns.tolist(),
        }
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    d = load_data()
    X_raw = np.asarray(d["X_raw"], float)
    X, _ = _fit_imputer(X_raw)
    styles = np.asarray(d["styles"]).astype(str)
    beers = np.asarray(d["beers"])
    names = np.asarray(names if names is not None else d["feature_names"]).astype(str)
    targets = np.asarray(targets if targets is not None else d["target_names"]).astype(str)
    q2 = q2[pd.to_numeric(q2.get("rank_shap_oof", q2.get("rank", 3)), errors="coerce") <= 3].copy()
    methods = ["gaussian_ot_sparse", "mean_shift_baseline"]
    mig = mig[mig.method.isin(methods) & (mig.variant == "exceedance_nonincrease")].copy()
    src_idx = np.where(styles == SOURCE_STYLE)[0]
    source_lookup = {str(beers[i]): X[i] for i in src_idx}
    scales = _training_scale(X)
    feature_pos = {_label_key(n): i for i, n in enumerate(names)}
    target_pos = {_label_key(n): i for i, n in enumerate(targets)}
    if not any(c in mig.columns for c in names):
        status = {
            "status": "pending",
            "reason": "Q3 migration columns do not match X feature names",
        }
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    import joblib

    predictor = joblib.load(predictor_path)
    ids = mig.beer.astype(str).tolist()
    source_matrix = np.vstack([source_lookup.get(b, np.full(len(names), np.nan)) for b in ids])
    if not np.isfinite(source_matrix).all():
        bad = sorted({ids[i] for i in range(len(ids)) if not np.isfinite(source_matrix[i]).all()})
        status = {
            "status": "pending",
            "reason": "Imputed source rows still contain nonfinite values",
            "unmatched_beers": bad,
        }
        pd.DataFrame(columns=empty_cols).to_csv(out_path, index=False, encoding="utf-8-sig")
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    migrated = mig[names].to_numpy(float)
    bundles = _prediction_bundle(predictor, np.vstack([source_matrix, migrated]))
    n = len(ids)
    raw = np.asarray(bundles.get("raw", bundles.get("z")), float)
    zpred = np.asarray(bundles.get("z", np.full_like(raw, np.nan)), float)
    grade = np.asarray(bundles.get("grade", np.full_like(raw, np.nan)), float)
    lower = np.asarray(bundles.get("lower_raw", np.full_like(raw, np.nan)), float)
    upper = np.asarray(bundles.get("upper_raw", np.full_like(raw, np.nan)), float)
    rows = []
    source_col = next((c for c in ["source", "origin", "role_evidence"] if c in q2.columns), None)
    for _, q in q2.iterrows():
        feature = str(q.feature)
        fi = feature_pos.get(_label_key(feature))
        target = str(q.target)
        ti = target_pos.get(_label_key(target))
        for k, (_, m) in enumerate(mig.iterrows()):
            beer = str(m.beer)
            source_value = float(source_matrix[k, fi]) if fi is not None else np.nan
            after_value = float(m[str(names[fi])]) if fi is not None else np.nan
            pred_ix = k
            after_ix = n + k
            rows.append(
                {
                    "target": target,
                    "rank_shap_oof": q.get("rank_shap_oof", np.nan),
                    "feature": feature,
                    "compound": q.get("compound", feature),
                    "module": q.get("module", ""),
                    "bootstrap_top3_frequency": q.get("bootstrap_top3_frequency", np.nan),
                    "bootstrap_median_rank": q.get("bootstrap_median_rank", np.nan),
                    "mean_abs_shap": q.get("mean_abs_shap", np.nan),
                    "outer_R2_style_adjusted": q.get("outer_R2_style_adjusted", np.nan),
                    "q2_source": q.get(source_col, "") if source_col else "",
                    "q2_origin": q.get("origin", ""),
                    "q2_unit": q.get("unit", ""),
                    "q2_sensory_threshold": q.get("sensory_threshold", np.nan),
                    "beer": beer,
                    "method": m.method,
                    "variant": m.variant,
                    "source_value": source_value,
                    "after_value": after_value,
                    "delta_raw": after_value - source_value if fi is not None else np.nan,
                    "delta_training_scale": (after_value - source_value) / scales[fi]
                    if fi is not None
                    else np.nan,
                    "q1_target_matched": ti is not None,
                    "q1_source_raw": raw[pred_ix, ti] if ti is not None else np.nan,
                    "q1_after_raw": raw[after_ix, ti] if ti is not None else np.nan,
                    "q1_delta_raw": raw[after_ix, ti] - raw[pred_ix, ti]
                    if ti is not None
                    else np.nan,
                    "q1_source_z": zpred[pred_ix, ti] if ti is not None else np.nan,
                    "q1_after_z": zpred[after_ix, ti] if ti is not None else np.nan,
                    "q1_delta_z": zpred[after_ix, ti] - zpred[pred_ix, ti]
                    if ti is not None
                    else np.nan,
                    "q1_source_grade": grade[pred_ix, ti] if ti is not None else np.nan,
                    "q1_after_grade": grade[after_ix, ti] if ti is not None else np.nan,
                    "q1_source_raw_lower": lower[pred_ix, ti] if ti is not None else np.nan,
                    "q1_source_raw_upper": upper[pred_ix, ti] if ti is not None else np.nan,
                    "q1_after_raw_lower": lower[after_ix, ti] if ti is not None else np.nan,
                    "q1_after_raw_upper": upper[after_ix, ti] if ti is not None else np.nan,
                    "interpretation": "Q2 association + Q1 model counterfactual; explanatory only, not causal evidence",
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    # Figure 32 uses the six most stable unique compounds and aggregates every
    # available Pils/Lager source beer; bars show means and full min–max ranges.
    summary_path = ARTIFACTS / "q3_migration_key_compounds_fig32.csv"
    top = (
        q2.sort_values("bootstrap_top3_frequency", ascending=False)
        .drop_duplicates("feature")
        .head(6)
    )
    summaries = []
    for _, q in top.iterrows():
        subset = result[
            (result.feature.astype(str) == str(q.feature))
            & (result.target.astype(str) == str(q.target))
        ]
        for method in methods:
            mset = subset[subset.method == method]
            for col, label in (
                ("delta_training_scale", "chemical_scaled"),
                ("q1_delta_raw", "sensory_raw"),
            ):
                vals = pd.to_numeric(mset[col], errors="coerce").dropna().to_numpy(float)
                if len(vals):
                    summaries.append(
                        {
                            "target": q.target,
                            "feature": q.feature,
                            "compound": q.get("compound", q.feature),
                            "bootstrap_top3_frequency": q.bootstrap_top3_frequency,
                            "method": method,
                            "measure": label,
                            "n_source_beers": len(vals),
                            "mean": float(vals.mean()),
                            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                            "min": float(vals.min()),
                            "max": float(vals.max()),
                        }
                    )
    summary = pd.DataFrame(summaries)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    if not summary.empty:
        import matplotlib.pyplot as plt
        from common import set_style, savefig, PALETTE

        set_style()
        compounds = top.to_dict("records")
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
        method_colors = {
            "gaussian_ot_sparse": PALETTE["teal"],
            "mean_shift_baseline": PALETTE["gray"],
        }
        labels = [
            f"{r['feature']} — {r['target']} (f={float(r['bootstrap_top3_frequency']):.2f})"
            for r in compounds
        ]
        y = np.arange(len(compounds))
        offsets = {"gaussian_ot_sparse": -0.13, "mean_shift_baseline": 0.13}
        for ax, measure, xlabel in [
            (axes[0], "chemical_scaled", "Δ化学字段 / 训练稳健尺度"),
            (axes[1], "sensory_raw", "Q1目标预测Δ（原始感官尺度）"),
        ]:
            for method in methods:
                means = []
                lo = []
                hi = []
                for r in compounds:
                    ss = summary[
                        (summary.feature == r["feature"])
                        & (summary.target == r["target"])
                        & (summary.method == method)
                        & (summary.measure == measure)
                    ]
                    means.append(float(ss.iloc[0]["mean"]) if len(ss) else np.nan)
                    lo.append(float(ss.iloc[0]["min"]) if len(ss) else np.nan)
                    hi.append(float(ss.iloc[0]["max"]) if len(ss) else np.nan)
                means = np.asarray(means)
                lo = np.asarray(lo)
                hi = np.asarray(hi)
                ok = np.isfinite(means)
                ax.errorbar(
                    means[ok],
                    (y + offsets[method])[ok],
                    xerr=np.vstack([means[ok] - lo[ok], hi[ok] - means[ok]]),
                    fmt="o",
                    capsize=3,
                    color=method_colors[method],
                    label=method.replace("gaussian_ot_sparse", "稀疏OT").replace(
                        "mean_shift_baseline", "均值平移"
                    ),
                )
            ax.axvline(0, color="#7F8B93", lw=0.8)
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", alpha=0.3)
        axes[0].set_yticks(y, labels)
        axes[0].invert_yaxis()
        axes[0].legend(fontsize=8)
        fig.suptitle("稳定Top化合物：11个源酒的变化均值与全范围（非因果解释）")
        fig.tight_layout()
        savefig(fig, "fig32_q3_key_compounds")
    status = {
        "status": "complete",
        "rows": len(result),
        "q2_top3_rows": len(q2),
        "migrated_source_rows": len(mig),
        "q1_predictor": "full_design_predictor",
        "interpretation": "explanatory, not causal",
    }
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


# 汇总生成、迁移与验证结果。
def run(seed: int = SEED):
    started = time.perf_counter()
    d = load_data()
    X = np.asarray(d["X_raw"], float)
    beers = np.asarray(d["beers"])
    styles = np.asarray(d["styles"]).astype(str)
    names = np.asarray(d["feature_names"]).astype(str)
    targets = np.asarray(d["target_names"]).astype(str)
    if X.shape[1] != 231:
        raise ValueError(f"Expected full 231-field spectra, got {X.shape[1]}")
    keep, derived = _derived_spec(names)
    internal = _role_indices(names, "internal_standard")
    derived_predictor_exclusions = sorted(set(derived + internal))
    if not len(keep):
        raise ValueError("No non-derived features available")
    split_path = ARTIFACTS / "splits.npz"
    if split_path.exists():
        zsplit = np.load(split_path, allow_pickle=False)
        split_pairs = [(zsplit[f"train_{i}"], zsplit[f"test_{i}"]) for i in range(OUTER_FOLDS)]
    else:
        outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
        split_pairs = list(outer.split(X, styles))
    val_rows = []
    tune_rows = []
    ablation_rows = []
    derived_rows = []
    derived_pred_rows = []
    outer_features = np.asarray([i for i in range(X.shape[1]) if i not in set(internal)], int)
    for fold, (tr, te) in enumerate(split_pairs, 1):
        xtr, med = _fit_imputer(X[tr])
        xte = np.where(np.isfinite(X[te]), X[te], med)
        outer_control_median = (
            np.nanmedian(xtr[:, internal], axis=0) if len(internal) else np.array([])
        )
        metric_train = xtr.copy()
        for col, val in zip(internal, outer_control_median):
            metric_train[:, col] = val
        nonderived = np.asarray(
            [i for i in range(len(names)) if i not in set(derived_predictor_exclusions)], int
        )
        for j in derived:
            actual = xte[:, j]
            xt = xtr[:, nonderived]
            xv = xte[:, nonderived]
            candidates = {
                "ridge_scaled": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                "gradient_boosting": GradientBoostingRegressor(
                    n_estimators=80,
                    max_depth=2,
                    min_samples_leaf=5,
                    learning_rate=0.04,
                    loss="huber",
                    random_state=seed + fold,
                ),
                "extra_trees": ExtraTreesRegressor(
                    n_estimators=80,
                    max_features=0.5,
                    min_samples_leaf=2,
                    n_jobs=1,
                    random_state=seed + fold,
                ),
            }
            for model_name, model_d in candidates.items():
                model_d.fit(xt, xtr[:, j])
                pred = model_d.predict(xv)
                r2 = float(
                    1
                    - np.sum((pred - actual) ** 2) / (np.sum((actual - actual.mean()) ** 2) + 1e-12)
                )
                nonneg = actual >= 0
                derived_rows.append(
                    {
                        "fold": fold,
                        "feature": names[j],
                        "model": model_name,
                        "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
                        "r2": r2,
                        "actual_negative_rate": float(np.mean(actual < 0)),
                        "prediction_negative_rate": float(np.mean(pred < 0)),
                        "negative_prediction_when_actual_nonnegative": float(
                            np.mean(pred[nonneg] < 0)
                        )
                        if nonneg.any()
                        else np.nan,
                        "reconstruction_applied": False,
                        "reason": "diagnostic only; no exact formula; all aggregate candidates excluded as predictors",
                    }
                )
                for kk, beer_ix in enumerate(te):
                    derived_pred_rows.append(
                        {
                            "fold": fold,
                            "beer": beers[beer_ix],
                            "style": styles[beer_ix],
                            "feature": names[j],
                            "model": model_name,
                            "actual": float(actual[kk]),
                            "predicted": float(pred[kk]),
                            "error": float(pred[kk] - actual[kk]),
                            "actual_negative": bool(actual[kk] < 0),
                            "predicted_negative": bool(pred[kk] < 0),
                        }
                    )
        st_tr = styles[tr]
        kappa, tune = _select_kappa(xtr, st_tr, outer_features, seed + fold * 17)
        tune.insert(0, "outer_fold", fold)
        tune_rows.extend(tune.to_dict("records"))
        model = EmpiricalCopula.fit(xtr, st_tr, outer_features, kappa)
        scale = _training_scale(xtr)
        for si, s in enumerate(sorted(set(styles[te].tolist()))):
            real = xte[styles[te] == s].copy()
            n = N_VALIDATION_GENERATION
            for col, val in zip(internal, outer_control_median):
                real[:, col] = val
            sample_seed = seed + fold * 1009 + si * 7919
            gh = model.sample(s, n, np.random.default_rng(sample_seed), conditional=True)
            g = np.tile(xtr[:1], (n, 1))
            g[:, outer_features] = gh
            for col, val in zip(internal, outer_control_median):
                g[:, col] = val
            val_rows.append(_metrics_row(fold, s, "hier_copula", g, real, scale, metric_train))
            # Independent empirical marginals preserve univariate shape only.
            ii = np.where(st_tr == s)[0]
            rng_ind = np.random.default_rng(sample_seed)
            gi = np.column_stack(
                [rng_ind.choice(xtr[ii, j], size=n, replace=True) for j in range(len(names))]
            )
            for col, val in zip(internal, outer_control_median):
                gi[:, col] = val
            ablation_rows.append(
                _metrics_row(fold, s, "independent_marginal", gi, real, scale, metric_train)
            )
            # Global copula ignores style-specific latent mean/covariance.
            gg = model.sample(s, n, np.random.default_rng(sample_seed), conditional=False)
            gx = np.tile(xtr[:1], (n, 1))
            gx[:, outer_features] = gg
            for col, val in zip(internal, outer_control_median):
                gx[:, col] = val
            ablation_rows.append(
                _metrics_row(fold, s, "global_copula", gx, real, scale, metric_train)
            )
            # Simple style-conditional multivariate Gaussian on standardized X.
            zs = xtr[ii][:, outer_features]
            mu = zs.mean(0)
            sd = np.std(zs, axis=0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            zz = (zs - mu) / sd
            cov = _regularized_cov(zz)
            zdraw = np.random.default_rng(sample_seed).multivariate_normal(
                np.zeros(len(outer_features)), cov, size=n, method="svd"
            )
            csub = np.clip(mu + zdraw * sd, np.min(zs, axis=0), np.max(zs, axis=0))
            cg = np.tile(xtr[:1], (n, 1))
            cg[:, outer_features] = csub
            for col, val in zip(internal, outer_control_median):
                cg[:, col] = val
            ablation_rows.append(
                _metrics_row(fold, s, "conditional_gaussian", cg, real, scale, metric_train)
            )
    validation = pd.DataFrame(val_rows)
    ablation = pd.DataFrame(ablation_rows)
    tuning = pd.DataFrame(tune_rows)
    derived_val = pd.DataFrame(derived_rows)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    validation.to_csv(ARTIFACTS / "q3_validation.csv", index=False)
    ablation.to_csv(ARTIFACTS / "q3_ablation.csv", index=False)
    tuning.to_csv(ARTIFACTS / "q3_kappa_tuning.csv", index=False)
    derived_val.to_csv(ARTIFACTS / "q3_derived_validation.csv", index=False)
    pd.DataFrame(derived_pred_rows).to_csv(
        ARTIFACTS / "q3_derived_holdout_predictions.csv", index=False
    )

    # A nonlinear relation may be used to rebuild an aggregate only when its
    # outer-fold held-out accuracy is strong and negative-value behavior agrees.
    rebuild_choice = {}
    rebuild_rows = []
    if not derived_val.empty:
        for feature, group in derived_val.groupby("feature"):
            summary = (
                group.groupby("model")
                .agg(
                    r2_mean=("r2", "mean"),
                    r2_min=("r2", "min"),
                    neg_actual=("actual_negative_rate", "mean"),
                    neg_pred=("prediction_negative_rate", "mean"),
                )
                .reset_index()
            )
            summary["score"] = (
                summary.r2_mean - 0.25 * (summary.neg_actual - summary.neg_pred).abs()
            )
            best = summary.sort_values("score", ascending=False).iloc[0]
            accept = bool(
                best.r2_mean >= 0.80
                and best.r2_min >= 0.75
                and abs(best.neg_actual - best.neg_pred) <= 0.08
            )
            if accept:
                rebuild_choice[str(feature)] = str(best.model)
            rebuild_rows.append(
                {
                    "feature": feature,
                    "selected_model": best.model if accept else "joint_empirical_marginal",
                    "best_candidate": best.model,
                    "r2_mean": float(best.r2_mean),
                    "r2_min": float(best.r2_min),
                    "actual_negative_rate": float(best.neg_actual),
                    "predicted_negative_rate": float(best.neg_pred),
                    "rebuild_applied": accept,
                    "rule": "mean R2>=0.80; minimum fold R2>=0.75; negative-rate gap<=0.08",
                }
            )
    pd.DataFrame(rebuild_rows).to_csv(ARTIFACTS / "q3_derived_rebuild_summary.csv", index=False)

    # Fit a joint baseline and a derived-aware final generator. Only candidates
    # that passed held-out relation checks are predicted from non-derived inputs.
    xf, med = _fit_imputer(X)
    all_features = np.arange(X.shape[1], dtype=int)
    internal_idx = np.asarray(internal, int)
    internal_median = (
        np.nanmedian(xf[:, internal_idx], axis=0) if len(internal_idx) else np.array([])
    )
    rebuild_idx = np.asarray([_find_feature(names, n) for n in rebuild_choice], int)
    joint_features = np.asarray(
        [i for i in all_features if i not in set(internal_idx.tolist())], int
    )
    gen_features = np.asarray(
        [i for i in joint_features if i not in set(rebuild_idx.tolist())], int
    )
    kappa, tune = _select_kappa(xf, styles, gen_features, seed + 991)
    tune.to_csv(ARTIFACTS / "q3_final_kappa.csv", index=False)
    final = EmpiricalCopula.fit(xf, styles, gen_features, kappa)
    joint = EmpiricalCopula.fit(xf, styles, joint_features, kappa)
    derived_models = _fit_selected_derived(xf, names, derived_predictor_exclusions, rebuild_choice)
    rg = np.random.default_rng(seed)
    gen_rows = []
    joint_rows = []
    for s in GEN_STYLES:
        if s not in set(styles):
            warnings.warn(f"Style missing; skipped: {s}")
            continue
        gx = xf[:SYNTHETIC_N].copy()
        gx[:, gen_features] = final.sample(s, SYNTHETIC_N, rg)
        for col, val in zip(internal_idx, internal_median):
            gx[:, col] = val
        gx = _apply_selected_derived(gx, derived_models)
        jx = xf[:SYNTHETIC_N].copy()
        jx[:, joint_features] = joint.sample(s, SYNTHETIC_N, rg)
        for col, val in zip(internal_idx, internal_median):
            jx[:, col] = val
        for ii, row in enumerate(gx):
            gen_rows.append({"style": s, "sample": ii, **dict(zip(names, row))})
        for ii, row in enumerate(jx):
            joint_rows.append({"style": s, "sample": ii, **dict(zip(names, row))})
    generated = pd.DataFrame(gen_rows)
    generated.to_csv(ARTIFACTS / "q3_generated.csv", index=False)
    generated_joint = pd.DataFrame(joint_rows)
    generated_joint.to_csv(ARTIFACTS / "q3_generated_joint.csv", index=False)
    control_rows = []
    for j in internal_idx:
        for label, frame in (
            ("final_reconstructed", generated),
            ("joint_baseline", generated_joint),
        ):
            values = frame[names[j]].to_numpy(float)
            control_rows.append(
                {
                    "variant": label,
                    "field": names[j],
                    "role": "internal_standard",
                    "training_median": float(internal_median[list(internal_idx).index(j)]),
                    "generated_min": float(np.nanmin(values)),
                    "generated_max": float(np.nanmax(values)),
                    "generated_sd": float(np.nanstd(values)),
                    "fixed_to_training_median": bool(
                        np.allclose(values, internal_median[list(internal_idx).index(j)])
                    ),
                }
            )
    pd.DataFrame(control_rows).to_csv(ARTIFACTS / "q3_generation_control_audit.csv", index=False)
    try:
        import joblib

        joblib.dump(derived_models, ARTIFACTS / "q3_derived_models.joblib")
    except Exception as exc:
        warnings.warn(f"Could not persist derived relation estimators: {exc}")

    # Gaussian OT transfer in empirical-Gaussian latent space. Retain the old
    # raw-scale mean shift only as an explicitly weak baseline.
    mig_rows = []
    constraint_details = []
    sens_rows = []
    constraint_rows = []
    transfer_rows = []
    transfer_sens_rows = []
    src = np.where(styles == SOURCE_STYLE)[0]
    tgt = np.where(styles == TARGET_STYLE)[0]
    thresholds = _threshold_info(names)
    source_measurement_rows = (
        _source_measurement_audit_rows(
            X[src], xf[src], beers[src], names, med, "full_dataset_median"
        )
        if len(src)
        else []
    )
    source_audit_columns = [
        "fold",
        "beer",
        "style",
        "defect",
        "feature",
        "source_original_value",
        "filled_value",
        "source_missing",
        "imputation_value",
        "imputation_scope",
        "source_matches_inferred_zero_floor_code",
        "transform",
        "feature_unit",
        "threshold_physical",
        "threshold_unit",
        "physical_comparability",
    ]
    pd.DataFrame(source_measurement_rows, columns=source_audit_columns).to_csv(
        ARTIFACTS / "q3_migration_source_measurement_audit.csv", index=False
    )
    predictor_path = ARTIFACTS / "q1_predictor.joblib"
    predictor = None
    if len(src) and len(tgt):
        src_x = xf[src]
        tgt_x = xf[tgt]
        transfer_idx = np.asarray(
            [i for i in range(len(names)) if i not in set(internal_idx.tolist())], int
        )
        transfer_ref = xf[:, transfer_idx]
        z_global = _empirical_to_gaussian(transfer_ref, transfer_ref)
        z_src = z_global[src]
        z_tgt = z_global[tgt]
        z_anchor, ot_params = _gaussian_ot_anchor(z_src, z_tgt, z_global, kappa)
        z_sparse, sparse_info = _sparse_latent_optimize(
            z_src,
            z_anchor,
            ot_params["cov_target"],
            l1=TRANSFER_L1,
            target_weight=TRANSFER_TARGET_WEIGHT,
            iterations=TRANSFER_ITERATIONS,
        )
        ot_anchor_raw = src_x.copy()
        ot_anchor_raw[:, transfer_idx] = _gaussian_to_empirical(z_anchor, transfer_ref)
        ot_sparse_raw = src_x.copy()
        ot_sparse_raw[:, transfer_idx] = _gaussian_to_empirical(z_sparse, transfer_ref)
        mean_baseline = _sparse_mean_transfer(src_x, tgt_x)
        if len(internal_idx):
            mean_baseline[:, internal_idx] = src_x[:, internal_idx]
        methods = {
            "gaussian_ot_anchor": ot_anchor_raw,
            "gaussian_ot_sparse": ot_sparse_raw,
            "mean_shift_baseline": mean_baseline,
        }
        for l1v in (0.5, 1.0, 2.0, 3.0, 4.0):
            for tw in (0.5, 1.0, 2.0):
                zcand, si = _sparse_latent_optimize(
                    z_src,
                    z_anchor,
                    ot_params["cov_target"],
                    l1=l1v,
                    target_weight=tw,
                    iterations=120,
                )
                transfer_sens_rows.append(
                    {
                        "l1": l1v,
                        "target_weight": tw,
                        **si,
                        "target_mahalanobis_mean": float(
                            np.mean(
                                _latent_target_distance(
                                    zcand, ot_params["mu_target"], ot_params["cov_target"]
                                )
                            )
                        ),
                        "anchor_rmse": float(np.sqrt(np.mean((zcand - z_anchor) ** 2))),
                        "seed": seed,
                        "prior_kappa": kappa,
                    }
                )
        if predictor_path.exists():
            import joblib

            predictor = joblib.load(predictor_path)
        sensory_proxy_by_method_variant = {}
        for method_name, candidate in methods.items():
            candidate = _apply_selected_derived(candidate, derived_models)
            strict, slack, details = _constrain_transfer(
                src_x,
                candidate,
                names,
                thresholds,
                beers[src],
                marginal_x=xf,
                source_original=X[src],
                imputation_median=med,
                imputation_scope="full_dataset",
            )
            strict = _apply_selected_derived(strict, derived_models)
            slack = _apply_selected_derived(slack, derived_models)
            sensory_by_variant = {}
            if predictor is not None:
                strict, strict_proxy = _protect_sensory_proxies(
                    src_x, strict, predictor, targets, names, keep, derived_models
                )
                slack, slack_proxy = _protect_sensory_proxies(
                    src_x, slack, predictor, targets, names, keep, derived_models
                )
                sensory_by_variant = {
                    "strict_nonincrease": strict_proxy,
                    "exceedance_nonincrease": slack_proxy,
                }
                sensory_proxy_by_method_variant[(method_name, "strict_nonincrease")] = strict_proxy
                sensory_proxy_by_method_variant[(method_name, "exceedance_nonincrease")] = (
                    slack_proxy
                )
            z_strict = _empirical_to_gaussian(strict[:, transfer_idx], transfer_ref)
            z_slack = _empirical_to_gaussian(slack[:, transfer_idx], transfer_ref)
            z_candidate = _empirical_to_gaussian(candidate[:, transfer_idx], transfer_ref)
            target_dist = {
                "ot_anchor_target_mahalanobis": float(
                    np.mean(
                        _latent_target_distance(
                            z_anchor, ot_params["mu_target"], ot_params["cov_target"]
                        )
                    )
                ),
                "candidate_target_mahalanobis": float(
                    np.mean(
                        _latent_target_distance(
                            z_candidate, ot_params["mu_target"], ot_params["cov_target"]
                        )
                    )
                ),
                "final_strict_mean_target_mahalanobis": float(
                    np.mean(
                        _latent_target_distance(
                            z_strict, ot_params["mu_target"], ot_params["cov_target"]
                        )
                    )
                ),
                "final_exceedance_mean_target_mahalanobis": float(
                    np.mean(
                        _latent_target_distance(
                            z_slack, ot_params["mu_target"], ot_params["cov_target"]
                        )
                    )
                ),
            }
            if method_name == "gaussian_ot_sparse":
                target_dist.update(sparse_info)
            detail_by_name = {x.get("feature"): x for x in details}
            for variant, mat in (("strict_nonincrease", strict), ("exceedance_nonincrease", slack)):
                for defect in DEFECTS:
                    jj = _find_feature(names, defect)
                    if jj is None:
                        continue
                    det = detail_by_name.get(str(names[jj]), {})
                    if variant == "strict_nonincrease":
                        passed = bool(np.all(mat[:, jj] <= src_x[:, jj] + 1e-8))
                        rule = "per-row model-scale value <= source"
                    elif det.get("threshold_status") == "unit_verified":
                        checks = det.get("exceedance_not_worse", [])
                        passed = bool(checks and all(checks))
                        rule = "per-row verified monotone model-scale threshold exceedance <= source; OAV exact only for uncensored values"
                    else:
                        passed = bool(np.all(mat[:, jj] <= src_x[:, jj] + 1e-8))
                        rule = "no verified unit/transform; fallback strict nonincrease"
                    detail_record = detail_by_name.get(str(names[jj]), {})
                    source_missing = np.asarray(
                        detail_record.get("source_was_missing", [False] * len(src_x)), bool
                    )
                    n_missing = int(source_missing.sum())
                    source_basis = (
                        "observed values; missing rows compared only with full-dataset median-imputed source value; true concentration unknown"
                        if n_missing
                        else "observed source measurements"
                    )
                    if n_missing:
                        rule += "; missing-source rows are constrained against the imputed model value, not the unknown true concentration"
                    constraint_rows.append(
                        {
                            "method": method_name,
                            "variant": variant,
                            "defect": defect,
                            "pass": passed,
                            "n_source": len(src_x),
                            "n_source_missing": n_missing,
                            "constraint_source_basis": source_basis,
                            "rule": rule,
                        }
                    )
                if predictor is None:
                    for defect in SENSORY_DEFECTS:
                        constraint_rows.append(
                            {
                                "method": method_name,
                                "variant": variant,
                                "defect": defect,
                                "pass": None,
                                "n_source": len(src_x),
                                "rule": "pending Q1 predictor; not assessed",
                            }
                        )
                else:
                    checks = sensory_by_variant[variant]
                    for defect in SENSORY_DEFECTS:
                        subset = [r for r in checks if r.get("defect") == defect]
                        if subset:
                            constraint_rows.append(
                                {
                                    "method": method_name,
                                    "variant": variant,
                                    "defect": defect,
                                    "pass": bool(all(r["nonincrease"] for r in subset)),
                                    "n_source": len(subset),
                                    "grid_search_failed_count": sum(
                                        r["grid_search_failed"] for r in subset
                                    ),
                                    "final_rollback_count": sum(
                                        bool(r.get("final_rollback")) for r in subset
                                    ),
                                    "rule": "Q1 sensory proxy no increase; 41-point alpha grid, source fallback if infeasible",
                                }
                            )
                        else:
                            constraint_rows.append(
                                {
                                    "method": method_name,
                                    "variant": variant,
                                    "defect": defect,
                                    "pass": None,
                                    "n_source": 0,
                                    "rule": "sensory target absent from Q1 predictor",
                                }
                            )
                for i, row in enumerate(mat):
                    mig_rows.append(
                        {
                            "beer": beers[src[i]],
                            "method": method_name,
                            "variant": variant,
                            **dict(zip(names, row)),
                        }
                    )
            pooled_iqr = _training_scale(xf)
            for i in range(len(src_x)):
                for j, nm in enumerate(names):
                    sens_rows.append(
                        {
                            "beer": beers[src[i]],
                            "method": method_name,
                            "feature": nm,
                            "source": src_x[i, j],
                            "anchor": candidate[i, j],
                            "ot_anchor": ot_anchor_raw[i, j],
                            "ot_sparse": ot_sparse_raw[i, j],
                            "strict": strict[i, j],
                            "exceedance_nonincrease": slack[i, j],
                            "delta_in_pooled_iqr": (candidate[i, j] - src_x[i, j]) / pooled_iqr[j],
                        }
                    )
            transfer_rows.append(
                {
                    "method": method_name,
                    **target_dist,
                    "raw_mean_abs_change": float(np.mean(np.abs(candidate - src_x))),
                    "latent_mean_abs_change": float(
                        np.mean(
                            np.abs(
                                _empirical_to_gaussian(candidate[:, transfer_idx], transfer_ref)
                                - z_src
                            )
                        )
                    ),
                    "sensory_proxy_grid": sensory_by_variant
                    if predictor is not None
                    else "pending Q1 predictor",
                }
            )
            constraint_details.append(
                {
                    "method": method_name,
                    "details": details,
                    "sensory_proxy_checks": sensory_by_variant
                    or "Q1 predictor unavailable; proxy constraints pending",
                }
            )
    pd.DataFrame(transfer_rows).to_csv(ARTIFACTS / "q3_migration_methods.csv", index=False)
    pd.DataFrame(transfer_sens_rows).to_csv(ARTIFACTS / "q3_migration_sensitivity.csv", index=False)
    migration_df = pd.DataFrame(mig_rows)
    migration_df.to_csv(ARTIFACTS / "q3_migration.csv", index=False)
    (ARTIFACTS / "q3_constraint_details.json").write_text(
        json.dumps(constraint_details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(sens_rows).to_csv(ARTIFACTS / "q3_migration_feature_audit.csv", index=False)
    pd.DataFrame(constraint_rows).to_csv(ARTIFACTS / "q3_constraint_summary.csv", index=False)
    control_migration = []
    for rec in mig_rows:
        for j in internal_idx:
            control_migration.append(
                {
                    "beer": rec["beer"],
                    "method": rec["method"],
                    "variant": rec["variant"],
                    "field": names[j],
                    "source": src_x[np.where(beers[src] == rec["beer"])[0][0], j],
                    "after": rec[str(names[j])],
                    "unchanged": bool(
                        abs(
                            float(rec[str(names[j])])
                            - float(src_x[np.where(beers[src] == rec["beer"])[0][0], j])
                        )
                        <= 1e-10
                    ),
                }
            )
    pd.DataFrame(control_migration).to_csv(
        ARTIFACTS / "q3_migration_control_audit.csv", index=False
    )

    if predictor_path.exists():
        if predictor is None:
            import joblib

            predictor = joblib.load(predictor_path)
        if len(generated):
            generated_bundle = _prediction_bundle(predictor, generated[names].to_numpy(float))
            generated_profile = pd.DataFrame(
                {"style": generated["style"], "sample": generated["sample"]}
            )
            generated_profile = _append_prediction_columns(
                generated_profile, "pred_", generated_bundle, targets
            )
            generated_profile.to_csv(ARTIFACTS / "q3_sensory_profile.csv", index=False)
        if len(migration_df):
            source_lookup = {str(int(beers[ix])): xf[ix] for ix in src}
            migration_beers = [str(int(beer)) for beer in migration_df["beer"]]
            migration_source = np.vstack([source_lookup[b] for b in migration_beers])
            migration_after = migration_df[names].to_numpy(float)
            joined_bundle = _prediction_bundle(
                predictor, np.vstack([migration_source, migration_after])
            )
            n_migration = len(migration_df)
            source_bundle = {k: np.asarray(v)[:n_migration] for k, v in joined_bundle.items()}
            after_bundle = {k: np.asarray(v)[n_migration:] for k, v in joined_bundle.items()}
            migration_profile = migration_df[["beer", "method", "variant"]].copy()
            migration_profile = _append_prediction_columns(
                migration_profile, "source_", source_bundle, targets
            )
            migration_profile = _append_prediction_columns(
                migration_profile, "after_", after_bundle, targets
            )
            migration_profile.to_csv(ARTIFACTS / "q3_migration_sensory_profile.csv", index=False)

            raw_source = np.asarray(source_bundle.get("raw", source_bundle.get("z")), float)
            raw_after = np.asarray(after_bundle.get("raw", after_bundle.get("z")), float)
            upper_source = np.asarray(source_bundle.get("upper_raw", raw_source), float)
            upper_after = np.asarray(after_bundle.get("upper_raw", raw_after), float)
            interval_aware = "upper_raw" in source_bundle and "upper_raw" in after_bundle
            sensory_indices = {str(name).lower(): j for j, name in enumerate(targets)}
            sensory_rows = []
            proxy_lookup = {}
            for (method_name, variant), records in sensory_proxy_by_method_variant.items():
                proxy_lookup[(method_name, variant)] = {
                    (int(r["beer_row"]), str(r["defect"]).lower()): r
                    for r in records
                    if "beer_row" in r
                }
            source_position = {str(int(beer)): i for i, beer in enumerate(beers[src])}
            for row_ix, migration_row in migration_df.iterrows():
                beer = str(int(migration_row["beer"]))
                source_ix = source_position[beer]
                method_name = str(migration_row["method"])
                variant = str(migration_row["variant"])
                proxies = proxy_lookup.get((method_name, variant), {})
                for defect in SENSORY_DEFECTS:
                    if defect.lower() not in sensory_indices:
                        continue
                    target_ix = sensory_indices[defect.lower()]
                    mean_delta = float(raw_after[row_ix, target_ix] - raw_source[row_ix, target_ix])
                    raw_nonincrease = bool(
                        raw_after[row_ix, target_ix] <= raw_source[row_ix, target_ix] + 1e-8
                    )
                    upper_nonincrease = bool(
                        upper_after[row_ix, target_ix] <= upper_source[row_ix, target_ix] + 1e-8
                    )
                    proxy = proxies.get((source_ix, str(targets[target_ix]).lower()), {})
                    sensory_rows.append(
                        {
                            "beer": int(migration_row["beer"]),
                            "method": method_name,
                            "variant": variant,
                            "defect": targets[target_ix],
                            "source_raw": float(raw_source[row_ix, target_ix]),
                            "after_raw": float(raw_after[row_ix, target_ix]),
                            "actual_delta": mean_delta,
                            "source_guard_upper": float(upper_source[row_ix, target_ix]),
                            "after_guard_upper": float(upper_after[row_ix, target_ix]),
                            "raw_nonincrease": raw_nonincrease,
                            "upper_nonincrease": upper_nonincrease,
                            "nonincrease": bool(raw_nonincrease and upper_nonincrease),
                            "grid_search_failed": proxy.get("grid_search_failed"),
                            "final_rollback": proxy.get("final_rollback"),
                            "fallback_to_source": proxy.get("fallback_to_source"),
                            "derived_rebuild_applied": proxy.get("derived_rebuild_applied"),
                            "final_check_pass": proxy.get("final_check_pass"),
                            "interval_aware": interval_aware,
                            "proxy": "Q1 full-design predictor counterfactual; not observed sensory assay",
                        }
                    )
            pd.DataFrame(sensory_rows).to_csv(ARTIFACTS / "q3_migration_sensory.csv", index=False)
    else:
        pd.DataFrame(columns=["style", "sample"]).to_csv(
            ARTIFACTS / "q3_sensory_profile.csv", index=False
        )
        pd.DataFrame(columns=["beer", "method", "variant"]).to_csv(
            ARTIFACTS / "q3_migration_sensory_profile.csv", index=False
        )
        pd.DataFrame(
            columns=[
                "beer",
                "method",
                "variant",
                "defect",
                "source_raw",
                "after_raw",
                "actual_delta",
                "source_guard_upper",
                "after_guard_upper",
                "raw_nonincrease",
                "upper_nonincrease",
                "nonincrease",
                "grid_search_failed",
                "final_rollback",
                "fallback_to_source",
                "derived_rebuild_applied",
                "final_check_pass",
                "interval_aware",
                "proxy",
            ]
        ).to_csv(ARTIFACTS / "q3_migration_sensory.csv", index=False)
    # Sensitivity over RNG seeds and κ values on final data; score against data,
    # explicitly labelled in-sample sensitivity rather than generalization.
    sensitivity = []
    scale = _training_scale(xf)
    for kk in KAPPA_GRID:
        mod = EmpiricalCopula.fit(xf, styles, gen_features, kk)
        for sd in (seed, seed + 1, seed + 7):
            rr = np.random.default_rng(sd)
            for s in GEN_STYLES:
                if s not in set(styles):
                    continue
                real = xf[styles == s].copy()
                for col, val in zip(internal_idx, internal_median):
                    real[:, col] = val
                h = mod.sample(s, len(real), rr)
                hfull = xf[: len(h)].copy()
                hfull[:, gen_features] = h
                for col, val in zip(internal_idx, internal_median):
                    hfull[:, col] = val
                hfull = _apply_selected_derived(hfull, derived_models)
                q = _score(hfull, real, scale)
                sensitivity.append(
                    {
                        "kappa": kk,
                        "seed": sd,
                        "style": s,
                        "score": q["w1_scaled"] + 0.25 * q["corr_rmse"],
                        **q,
                    }
                )
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(ARTIFACTS / "q3_sensitivity.csv", index=False)
    compare = pd.concat([validation, ablation], ignore_index=True)
    real_frame = pd.DataFrame(X, columns=names)
    real_frame["style"] = styles
    _figures(
        compare,
        generated,
        pd.DataFrame(sens_rows),
        sensitivity,
        pd.DataFrame(constraint_rows),
        real_frame,
        tune,
    )
    _outer_migration_proxy_validation(
        X, styles, beers, names, targets, split_pairs, _threshold_info(names), seed
    )
    key_join_status = _write_key_compound_explanation(names, targets)
    runtime = pd.DataFrame(
        [
            {
                "seed": seed,
                "outer_folds": OUTER_FOLDS,
                "inner_folds": INNER_FOLDS,
                "kappa_selected_final": kappa,
                "reconstructed_fields": ";".join(rebuild_choice),
                "ot_l1": TRANSFER_L1,
                "ot_target_weight": TRANSFER_TARGET_WEIGHT,
                "elapsed_seconds": time.perf_counter() - started,
                "n_beers": len(X),
                "n_features": X.shape[1],
                "thread_limit": 3,
                "key_compound_join_status": key_join_status.get("status", "unknown"),
            }
        ]
    )
    runtime.to_csv(ARTIFACTS / "q3_runtime.csv", index=False)
    print(
        f"Q3 completed: generated={len(generated)}, validation_rows={len(validation)}, final_kappa={kappa:.2f}, elapsed={runtime.elapsed_seconds.iloc[0]:.1f}s"
    )
    print(
        validation.groupby("model")[
            ["w1_scaled", "corr_rmse", "unique_fraction", "near_duplicate_rate"]
        ]
        .mean()
        .to_string()
    )
    if not predictor_path.exists():
        print("Q1 predictor unavailable: sensory profile intentionally not fabricated.")


if __name__ == "__main__":
    try:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=3):
            run()
    except ImportError:
        run()
