"""Repeated out-of-bag evidence for Q2 compound ranking.

One stratified bootstrap ExtraTrees fit supplies MDI, held-out TreeSHAP, and
style-conditional out-of-bag permutation scores. All outputs are isolated under
solution/optimization_v3/q2/ and the legacy Q2 products are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import data

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "optimization_v3" / "q2"
LEGACY = Path(__file__).resolve().parent / "tables" / "q2"
SEED = 20261027
N_REPLICATES = 200
N_TREES = 40
N_JOBS = 6
N_PERMUTATIONS = 3


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# 加载数据及符合字典规则的候选字段。
def _load():
    bundle = data.load_data()
    x = pd.DataFrame(np.asarray(bundle["X_raw"], float), columns=list(map(str, bundle["feature_names"])))
    y = pd.DataFrame(np.asarray(bundle["y_z"], float), columns=list(map(str, bundle["target_names"])))
    styles = np.asarray(bundle["styles"]).astype(str)
    dictionary = pd.read_csv(data.TABLES / "feature_dictionary.csv")
    for column in dictionary.columns:
        if dictionary[column].dtype == object:
            dictionary[column] = dictionary[column].fillna("")
    if "top3_eligible" not in dictionary:
        raise ValueError("Candidate eligibility contract is missing")
    eligible = dictionary["top3_eligible"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    if not np.array_equal(eligible.to_numpy(), dictionary.role.astype(str).eq("compound").to_numpy()):
        raise ValueError("Eligibility differs from the official role=compound contract")
    candidates = dictionary.loc[eligible, "field_name"].astype(str).tolist()
    if len(candidates) != 217 or len(set(candidates)) != 217 or not set(candidates) <= set(x.columns):
        raise ValueError(f"Unexpected eligible compound set: {len(candidates)}")
    style_x = pd.get_dummies(pd.Series(styles, name="beer_style"), prefix="style", dtype=float)
    xx = pd.concat([x.reset_index(drop=True), style_x.reset_index(drop=True)], axis=1)
    metadata = dictionary.set_index("field_name")[["display_name", "role"]]
    module_file = LEGACY / "q2_network_modules.csv"
    modules = pd.read_csv(module_file).set_index("feature")["module"].astype(str).to_dict()
    missing_modules = sorted(set(candidates) - set(modules))
    if missing_modules:
        raise ValueError(f"Missing audited network module assignment: {missing_modules[:5]}")
    return xx, y, styles, candidates, metadata, modules


# 在各风格内有放回抽样，并保留袋外样本。
def _draw(styles: np.ndarray, rep: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED + rep)
    groups = [np.flatnonzero(styles == style).astype(np.int32) for style in np.unique(styles)]
    draw = np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in groups]).astype(np.int32)
    oob = np.setdiff1d(np.arange(len(styles), dtype=np.int32), np.unique(draw))
    return draw, oob


# 在抽样样本拟合并计算候选的重要性证据。
def _replicate(rep, x_values, y_values, styles, feature_names, target_names, candidates, candidate_idx, target_ids):
    draw, oob = _draw(styles, rep)
    xdraw = pd.DataFrame(x_values[draw], columns=feature_names)
    medians = xdraw.median(axis=0, numeric_only=True)
    # Preserve the legacy ExtraTrees numeric path (float64) for a direct MDI check.
    xdraw = xdraw.fillna(medians).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    xo = pd.DataFrame(x_values[oob], columns=feature_names).fillna(medians).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    n_features, n_targets = len(feature_names), len(target_names)
    mdi = np.empty((n_targets, n_features), dtype=np.float32)
    tree_shap = np.empty((n_targets, n_features), dtype=np.float32)
    perm = np.empty((n_targets, len(candidates)), dtype=np.float32)
    oob_prediction = np.full((n_targets, len(styles)), np.nan, dtype=np.float32)
    style_baseline = np.full((n_targets, len(styles)), np.nan, dtype=np.float32)
    oob_r2 = np.empty(n_targets, dtype=np.float32)
    rng = np.random.default_rng(SEED + 104729 * (rep + 1))
    style_indices = [np.flatnonzero(styles[oob] == style) for style in np.unique(styles)]
    for ti in range(n_targets):
        model = ExtraTreesRegressor(
            n_estimators=N_TREES,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=False,
            random_state=SEED + 31 * rep + ti,
            n_jobs=1,
        )
        model.fit(xdraw, y_values[draw, ti])
        yp = model.predict(xo)
        ytest = y_values[oob, ti]
        mdi[ti] = model.feature_importances_
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(xo, check_additivity=False)
        tree_shap[ti] = np.mean(np.abs(np.asarray(sv)), axis=0)
        oob_prediction[ti, oob] = yp
        for style in np.unique(styles[oob]):
            train_style = styles[draw] == style
            held_style = styles[oob] == style
            style_baseline[ti, oob[held_style]] = float(np.mean(y_values[draw[train_style], ti]))
        oob_r2[ti] = r2_score(ytest, yp) if np.std(ytest) > 0 else np.nan
        base_mse = mean_squared_error(ytest, yp)

        # Conditional permutation within observed style preserves the style
        # composition of each held-out subset and keeps style indicators fixed.
        for start in range(0, len(candidates), 20):
            col_ids = candidate_idx[start : start + 20]
            feature_batch = []
            for feature_idx in col_ids:
                for _ in range(N_PERMUTATIONS):
                    xp = xo.copy()
                    for rows in style_indices:
                        if len(rows) > 1:
                            xp[rows, feature_idx] = xp[rng.permutation(rows), feature_idx]
                    feature_batch.append(xp)
            pred = model.predict(np.vstack(feature_batch)).reshape(len(col_ids), N_PERMUTATIONS, len(oob))
            perm[ti, start : start + len(col_ids)] = (
                np.mean((pred - ytest[None, None, :]) ** 2, axis=2).mean(axis=1) - base_mse
            )
    return rep, draw, np.isin(np.arange(len(styles)), oob), mdi, tree_shap, perm, oob_prediction, style_baseline, oob_r2


def pilot(reps: int, targets: int) -> dict:
    x, y, styles, candidates, _, _ = _load()
    tids = list(range(min(targets, len(y.columns))))
    started = time.perf_counter()
    result = _replicate(
        0, x.to_numpy(float), y.iloc[:, tids].to_numpy(float), styles,
        list(x.columns), list(y.columns[t] for t in tids), candidates,
        np.array([x.columns.get_loc(c) for c in candidates]), tids,
    )
    seconds = time.perf_counter() - started
    return {
        "status": "pilot_passed", "reps": reps, "targets": len(tids),
        "permutation_repeats": N_PERMUTATIONS, "trees": N_TREES,
        "seconds_one_replicate_targets": seconds,
        "projected_200_all_target_seconds_single_worker": seconds * N_REPLICATES * len(y.columns) / len(tids),
        "oob_n": int(result[2].sum()), "candidate_count": len(candidates),
        "feature_count_including_style": len(x.columns),
    }


# 重要性并列时按固定候选顺序稳定排序。
def _rank_desc(a: np.ndarray) -> np.ndarray:
    # Stable deterministic tie-breaking by the fixed candidate order.
    return np.argsort(np.argsort(-a, axis=1, kind="stable"), axis=1, kind="stable") + 1


# 汇总重复抽样结果并保存候选排序证据。
def run(replicates: int = N_REPLICATES, workers: int = N_JOBS, pilot_only: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, styles, candidates, metadata, modules = _load()
    if pilot_only:
        result = pilot(replicates, min(5, len(y.columns)))
        (OUT / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        return
    if replicates != N_REPLICATES:
        raise ValueError("Final evidence contract requires exactly 200 matched MDI/consensus replicates")
    legacy_inputs = ["q2_bootstrap_importance_long.csv", "q2_bootstrap_indices.npz", "q2_bootstrap_progress.json",
                     "q2_bootstrap_top3_compounds.csv", "q2_bootstrap_jaccard_by_target.csv",
                     "q2_bootstrap_module_stability.csv"]
    before = {name: _sha(LEGACY / name) for name in legacy_inputs}
    progress_path = OUT / "progress.json"
    cache_path = OUT / "bootstrap_evidence_v3.npz"
    if progress_path.exists() != cache_path.exists():
        raise RuntimeError("Incomplete checkpoint pair")

    xa, ya = x.to_numpy(float), y.to_numpy(float)
    names, targets = list(map(str, x.columns)), list(map(str, y.columns))
    cidx = np.array([names.index(c) for c in candidates], dtype=np.int32)
    results = []
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            results = [tuple(z[k][i].copy() for k in ("replicates", "draws", "oob_mask", "mdi", "tree_shap", "permutation_mse_delta", "oob_prediction", "style_baseline_prediction", "oob_r2")) for i in range(len(z["replicates"]))]
        if [int(z[0]) for z in results] != list(range(len(results))):
            raise RuntimeError("Invalid checkpoint replicate IDs")
    started = time.perf_counter()
    for block_start in range(len(results), replicates, 5):
        reps = list(range(block_start, min(replicates, block_start + 5)))
        block = Parallel(n_jobs=workers, backend="loky", batch_size=1, max_nbytes="20M")(
            delayed(_replicate)(r, xa, ya, styles, names, targets, candidates, cidx, list(range(len(targets))))
            for r in reps
        )
        results.extend(block)
        arrays = {
            "replicates": np.array([z[0] for z in results], dtype=np.int16),
            "draws": np.stack([z[1] for z in results]),
            "oob_mask": np.stack([z[2] for z in results]),
            "mdi": np.stack([z[3] for z in results]),
            "tree_shap": np.stack([z[4] for z in results]),
            "permutation_mse_delta": np.stack([z[5] for z in results]),
            "oob_prediction": np.stack([z[6] for z in results]),
            "style_baseline_prediction": np.stack([z[7] for z in results]),
            "oob_r2": np.stack([z[8] for z in results]),
        }
        tmp = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(cache_path)
        pd.DataFrame({"completed_replicates": [z[0] for z in results], "updated_local": [time.strftime("%Y-%m-%d %H:%M:%S")] * len(results)}).to_csv(OUT / "checkpoints.csv", index=False)
        progress_path.write_text(json.dumps({
            "status": "running", "completed": len(results), "total": replicates,
            "workers": workers, "trees": N_TREES, "permutation_repeats": N_PERMUTATIONS,
            "elapsed_seconds": time.perf_counter() - started,
        }, indent=2), encoding="utf-8")
        print(f"Q2 v3 checkpoint {len(results)}/{replicates}; {time.perf_counter()-started:.1f}s", flush=True)

    if len(results) == replicates and "arrays" not in locals():
        with np.load(cache_path, allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
    mdi = arrays["mdi"][:, :, cidx]
    sv = arrays["tree_shap"][:, :, cidx]
    pm = arrays["permutation_mse_delta"]
    # Candidate-local ranks are comparable across method scales. Permutation
    # scores retain negative values; they rank below positive held-out drops.
    mdi_rank = np.argsort(np.argsort(-mdi, axis=2, kind="stable"), axis=2, kind="stable") + 1
    shap_rank = np.argsort(np.argsort(-sv, axis=2, kind="stable"), axis=2, kind="stable") + 1
    perm_rank = np.argsort(np.argsort(-pm, axis=2, kind="stable"), axis=2, kind="stable") + 1
    fused_rank_score = (mdi_rank + shap_rank + perm_rank) / 3.0
    fused_rank = np.argsort(np.argsort(fused_rank_score, axis=2, kind="stable"), axis=2, kind="stable") + 1

    pred = arrays["oob_prediction"]
    pred_style = arrays["style_baseline_prediction"]
    n = len(styles)
    pred_sum = np.zeros((n, len(targets)), dtype=np.float64)
    pred_style_sum = np.zeros((n, len(targets)), dtype=np.float64)
    pred_count = np.zeros(n, dtype=np.int16)
    for ri, mask in enumerate(arrays["oob_mask"]):
        pred_sum[mask] += np.nan_to_num(pred[ri][:, mask].T)
        pred_style_sum[mask] += np.nan_to_num(pred_style[ri][:, mask].T)
        pred_count[mask] += 1
    oof = pred_sum / np.maximum(pred_count[:, None], 1)
    oof_style = pred_style_sum / np.maximum(pred_count[:, None], 1)
    target_perf = []
    for ti, target in enumerate(targets):
        valid = pred_count > 0
        target_perf.append({
            "target": target, "n_oob_rows": int(valid.sum()), "mean_oob_predictions_per_row": float(pred_count[valid].mean()),
            "oob_ensemble_r2": float(r2_score(ya[valid, ti], oof[valid, ti])),
            "style_only_oob_r2": float(r2_score(ya[valid, ti], oof_style[valid, ti])),
            "chemistry_incremental_skill": float(1 - mean_squared_error(ya[valid, ti], oof[valid, ti]) / max(mean_squared_error(ya[valid, ti], oof_style[valid, ti]), 1e-12)),
            "oob_rmse": float(mean_squared_error(ya[valid, ti], oof[valid, ti]) ** 0.5),
            "oob_mae": float(mean_absolute_error(ya[valid, ti], oof[valid, ti])),
        })
    perf = pd.DataFrame(target_perf)
    perf.to_csv(OUT / "q2_oob_target_performance.csv", index=False)
    r2_map = perf.set_index("target").oob_ensemble_r2.to_dict()
    skill_map = perf.set_index("target").chemistry_incremental_skill.to_dict()

    names_by_feature = metadata["display_name"].to_dict()
    evidence_rows = []
    top_rows = []
    target_j = []
    module_array = np.array([modules[c] for c in candidates], dtype=object)
    for ti, target in enumerate(targets):
        mr = mdi_rank[:, ti, :]
        sr = shap_rank[:, ti, :]
        pr = perm_rank[:, ti, :]
        fr = fused_rank[:, ti, :]
        mtop = mr <= 3
        ftop = fr <= 3
        agree = ((mr <= 11).astype(int) + (sr <= 11).astype(int) + ((pr <= 11) & (pm[:, ti, :] > 0)).astype(int)) >= 2
        m_freq, f_freq, agree_freq = mtop.mean(axis=0), ftop.mean(axis=0), agree.mean(axis=0)
        mod_freq = {m: float(ftop[:, module_array == m].any(axis=1).mean()) for m in sorted(set(module_array))}
        means = {"mdi": mdi[:, ti, :].mean(axis=0), "shap": sv[:, ti, :].mean(axis=0), "perm": pm[:, ti, :].mean(axis=0)}
        mr_mean = mr.mean(axis=0)
        sr_mean = sr.mean(axis=0)
        pr_mean = pr.mean(axis=0)
        fr_mean = fr.mean(axis=0)
        r2 = r2_map[target]
        incremental_skill = skill_map[target]
        gated = r2 > 0 and incremental_skill > 0
        for j, feature in enumerate(candidates):
            p = f_freq[j]
            z = 1.959963984540054
            denom = 1 + z*z/replicates
            center = (p + z*z/(2*replicates))/denom
            half = z*np.sqrt(p*(1-p)/replicates + z*z/(4*replicates**2))/denom
            # A/B indicate repeatable model dependence, not causality.
            if gated and f_freq[j] >= 0.60 and agree_freq[j] >= 0.50 and mod_freq[modules[feature]] >= 0.60:
                grade = "A"
            elif gated and f_freq[j] >= 0.35 and agree_freq[j] >= 0.35:
                grade = "B"
            elif gated:
                grade = "C"
            else:
                grade = "D"
            evidence_rows.append({
                "target": target, "feature": feature, "display_name": names_by_feature.get(feature, feature),
                "module": modules[feature], "mdi_mean": float(means["mdi"][j]), "mdi_rank": float(mr_mean[j]),
                "shap_mean_abs_oob": float(means["shap"][j]), "shap_rank": float(sr_mean[j]),
                "permutation_delta_mse": float(means["perm"][j]), "permutation_rank": float(pr_mean[j]),
                "mdi_top3_frequency": float(m_freq[j]), "consensus_top3_frequency": float(f_freq[j]), "consensus_frequency_wilson_low": float(center-half), "consensus_frequency_wilson_high": float(center+half),
                "two_of_three_top11_frequency": float(agree_freq[j]), "module_consensus_frequency": mod_freq[modules[feature]], "module_alternative_frequency": float(mod_freq[modules[feature]] - f_freq[j]),
                "consensus_mean_rank": float(fr_mean[j]), "evidence_grade": grade,
                "oob_ensemble_r2": r2, "chemistry_incremental_skill": incremental_skill,
                "predictability_gate": bool(gated),
            })
        selected = np.argsort(fr_mean, kind="stable")[:3]
        for rank, j in enumerate(selected, start=1):
            feature = candidates[j]
            row = evidence_rows[-len(candidates) + j].copy()
            row["consensus_rank"] = rank
            top_rows.append(row)
        # Pairwise bootstrap Jaccard, using all 200 matched replicates.
        def pairwise(top):
            sets = [set(np.flatnonzero(row)) for row in top]
            values = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
            return float(np.mean(values))
        jm, jf = pairwise(mtop), pairwise(ftop)
        modal_m = np.flatnonzero(mtop.mean(axis=0) >= np.max(mtop.mean(axis=0)))
        modal_f = np.flatnonzero(ftop.mean(axis=0) >= np.max(ftop.mean(axis=0)))
        target_j.append({
            "target": target, "mdi_pairwise_jaccard": jm, "consensus_pairwise_jaccard": jf,
            "jaccard_gain": jf - jm, "mdi_modal_tie_count": int(len(modal_m)),
            "consensus_modal_tie_count": int(len(modal_f)), "n_replicates": replicates,
            "oob_ensemble_r2": r2, "chemistry_incremental_skill": incremental_skill,
            "predictability_gate": bool(gated),
        })
    evidence = pd.DataFrame(evidence_rows)
    top = pd.DataFrame(top_rows)
    stability = pd.DataFrame(target_j)
    evidence.to_csv(OUT / "q2_feature_evidence.csv", index=False)
    top.to_csv(OUT / "q2_top3_consensus.csv", index=False)
    stability.to_csv(OUT / "q2_stability_by_target.csv", index=False)

    # Preserve the exact 200-replicate raw evidence in compressed numeric form.
    after = {name: _sha(LEGACY / name) for name in legacy_inputs}
    summary = {
        "status": "complete", "n_beers": n, "n_raw_features": x.shape[1],
        "n_style_features": x.shape[1] - len(np.asarray(data.load_data()["feature_names"])),
        "n_candidates": len(candidates), "n_targets": len(targets), "n_replicates": replicates,
        "n_estimators": N_TREES, "permutation_repeats": N_PERMUTATIONS,
        "selector": "mean candidate rank across same-fit ExtraTrees MDI, OOB mean-absolute TreeSHAP, and style-conditional OOB permutation delta-MSE; lower is preferred",
        "pure_mdi_baseline": "same 200 fitted models and same bootstrap draws; top 3 by candidate-only MDI",
        "oob_prediction_note": "Repeated stratified-bootstrap out-of-bag ensemble; each prediction uses fits whose bootstrap draw excluded that beer. Descriptive, not an independent outer-CV estimate.",
        "stability_note": "Resampling selection frequencies and within-target pairwise Jaccard; no classical stability-selection false-discovery guarantee.",
        "mean_mdi_pairwise_jaccard": float(stability.mdi_pairwise_jaccard.mean()),
        "mean_consensus_pairwise_jaccard": float(stability.consensus_pairwise_jaccard.mean()),
        "mean_paired_target_gain": float(stability.jaccard_gain.mean()),
        "gain_target_quantiles_025_975": [float(stability.jaccard_gain.quantile(.025)), float(stability.jaccard_gain.quantile(.975))],
        "passes_research_expectation": bool(stability.consensus_pairwise_jaccard.mean() >= .30 and stability.jaccard_gain.mean() >= .05),
        "median_target_oob_ensemble_r2": float(perf.oob_ensemble_r2.median()),
        "legacy_q2_bootstrap_sha256_before": before,
        "legacy_q2_bootstrap_sha256_after": after,
        "legacy_q2_bootstrap_unchanged": before == after,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    if before != after:
        raise RuntimeError("Legacy Q2 bootstrap source files changed during the V3 run")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "progress.json").write_text(json.dumps({**summary, "status": "complete"}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replicates", type=int, default=N_REPLICATES)
    parser.add_argument("--workers", type=int, default=N_JOBS)
    args = parser.parse_args()
    run(args.replicates, args.workers, args.pilot)
