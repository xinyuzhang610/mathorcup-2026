
"""Exploratory sparse target-direction search under frozen Q3 constraints.

This is an independent final-design feasibility study. It does not overwrite
the official Q3 generation, migration, or outer-fold validation artifacts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import q3
from data import ARTIFACTS, TABLES, load_data

SEED = 20261030
CANDIDATES_PER_SOURCE = 600
MOVEMENT_FLOOR = 0.01
TOL = 1e-8
MASK_DENSITIES = np.asarray([0.10, 0.20, 0.35, 0.50, 0.75, 1.00])


# 按样本及字段顺序从审计表恢复矩阵。
def _matrix_from_feature_audit(
    audit: pd.DataFrame, method: str, beers: np.ndarray, names: np.ndarray
) -> np.ndarray:
    group = audit[audit.method == method]
    rows = []
    for beer in beers:
        one = group[group.beer == beer].set_index("feature").reindex(names)
        if one["anchor"].isna().any():
            missing = one.index[one["anchor"].isna()].tolist()
            raise ValueError(f"Missing saved Q3 proposal values for {method}/{beer}: {missing[:5]}")
        rows.append(one["anchor"].to_numpy(float))
    return np.asarray(rows, float)


# 保留源样本相对重建模型的残差，使零移动对应源值。
def _residual_anchored_derived(
    x: np.ndarray, source: np.ndarray, derived_models: dict
) -> np.ndarray:
    """Use f(x_new)+[x_source-f(x_source)] so alpha=0 is the measured source."""
    x = np.asarray(x, float)
    source = np.asarray(source, float)
    out = q3._apply_selected_derived(x, derived_models)
    source_fit = q3._apply_selected_derived(source, derived_models)
    for j in derived_models:
        out[:, j] += source[:, j] - source_fit[:, j]
    return out


# 围绕源样本和给定方向生成候选。
def _generate_candidates(
    source: np.ndarray,
    directions: np.ndarray,
    free_idx: np.ndarray,
    rng: np.random.Generator,
    n_candidates: int,
    source_beer: int,
) -> tuple[np.ndarray, list[dict]]:
    p = source.shape[0]
    methods = ["gaussian_ot_anchor", "gaussian_ot_sparse", "mean_shift_baseline"]
    proposals = directions[:, free_idx]
    candidates = np.empty((n_candidates, p), float)
    metadata = []
    for k in range(n_candidates):
        if k < len(methods):
            weights = np.eye(len(methods))[k]
            density = 1.0
            step = 1.0
        elif k % 4 == 0:
            weights = np.eye(len(methods))[int(rng.integers(0, len(methods)))]
            density = float(rng.choice(MASK_DENSITIES))
            step = float(rng.uniform(0.15, 1.0))
        else:
            weights = rng.dirichlet(np.ones(len(methods)))
            density = float(rng.choice(MASK_DENSITIES))
            step = float(rng.uniform(0.15, 1.0))
        direction = weights @ proposals
        mask = rng.random(len(free_idx)) < density
        delta = np.zeros(p, float)
        delta[free_idx] = step * direction * mask
        candidates[k] = source + delta
        metadata.append(
            {
                "beer": int(source_beer),
                "candidate_id": int(k),
                "direction_anchor_weight": float(weights[0]),
                "direction_sparse_ot_weight": float(weights[1]),
                "direction_mean_shift_weight": float(weights[2]),
                "mask_density": density,
                "n_masked_coordinates": int(mask.sum()),
                "step_size": step,
            }
        )
    return candidates, metadata


# 按训练折构造候选并汇总筛选结果。
def run(seed: int = SEED, candidates_per_source: int = CANDIDATES_PER_SOURCE) -> None:
    started = time.perf_counter()
    d = load_data()
    X = np.asarray(d["X_raw"], float)
    beers = np.asarray(d["beers"])
    styles = np.asarray(d["styles"]).astype(str)
    names = np.asarray(d["feature_names"]).astype(str)
    targets = np.asarray(d["target_names"]).astype(str)
    xf, med = q3._fit_imputer(X)

    source_idx = np.where(styles == q3.SOURCE_STYLE)[0]
    target_idx = np.where(styles == q3.TARGET_STYLE)[0]
    source_x = xf[source_idx]
    source_beers = beers[source_idx]
    if len(source_idx) != 11 or not len(target_idx):
        raise ValueError(
            f"Expected 11 source beers and a nonempty target style; got {len(source_idx)} / {len(target_idx)}"
        )

    q2_file = TABLES / "q2" / "q2_top3_50x3.csv"
    q1_file = ARTIFACTS / "q1_predictor.joblib"
    proposal_file = ARTIFACTS / "q3_migration_feature_audit.csv"
    derived_file = ARTIFACTS / "q3_derived_models.joblib"
    for path in (q2_file, q1_file, proposal_file, derived_file):
        if not path.exists():
            raise FileNotFoundError(path)
    q2 = pd.read_csv(q2_file)
    if len(q2) != 150:
        raise ValueError(f"Expected the final 150-row Q2 Top-3 table; found {len(q2)}")

    audit = pd.read_csv(proposal_file)
    methods = ["gaussian_ot_anchor", "gaussian_ot_sparse", "mean_shift_baseline"]
    directions = np.stack(
        [_matrix_from_feature_audit(audit, m, source_beers, names) - source_x for m in methods],
        axis=1,
    )
    derived_models = joblib.load(derived_file)
    internal = np.asarray(q3._role_indices(names, "internal_standard"), int)
    derived_idx = np.asarray(list(derived_models.keys()), int)
    blocked = set(internal.tolist()) | set(derived_idx.tolist())
    free_idx = np.asarray([j for j in range(len(names)) if j not in blocked], int)
    if not len(free_idx):
        raise ValueError("No free non-derived coordinates are available for the search")

    # Target covariance and marginals are fitted from the full data only for this
    # full-data design study; no outer-fold score is recomputed or overwritten.
    transfer_idx = np.asarray(
        [j for j in range(len(names)) if j not in set(internal.tolist())], int
    )
    transfer_reference = xf[:, transfer_idx]
    z_global = q3._empirical_to_gaussian(transfer_reference, transfer_reference)
    z_source = z_global[source_idx]
    z_target = z_global[target_idx]
    _, ot_params = q3._gaussian_ot_anchor(
        z_source,
        z_target,
        z_global,
        float(pd.read_csv(ARTIFACTS / "q3_runtime.csv").iloc[0]["kappa_selected_final"]),
    )
    source_distance = q3._latent_target_distance(
        z_source, ot_params["mu_target"], ot_params["cov_target"]
    )
    scales = q3._training_scale(xf)
    predictor = joblib.load(q1_file)
    thresholds = q3._threshold_info(names)
    rng = np.random.default_rng(seed)

    candidate_raw = []
    candidate_meta = []
    source_rows = []
    source_original_rows = []
    for i, beer in enumerate(source_beers):
        proposals = _generate_candidates(
            source_x[i],
            directions[i],
            free_idx,
            rng,
            int(candidates_per_source),
            int(beer),
        )
        cand, meta = proposals
        candidate_raw.append(cand)
        candidate_meta.extend(meta)
        source_rows.extend([source_x[i]] * len(cand))
        source_original_rows.extend([X[source_idx[i]]] * len(cand))
    candidate_raw = np.vstack(candidate_raw)
    repeated_source = np.asarray(source_rows, float)
    repeated_original = np.asarray(source_original_rows, float)
    repeated_beers = np.asarray([r["beer"] for r in candidate_meta], int)

    # Enforce the existing per-feature strict chemical nonincrease projection.
    chemically_projected, _, _ = q3._constrain_transfer(
        repeated_source,
        candidate_raw,
        names,
        thresholds,
        repeated_beers,
        marginal_x=xf,
        source_original=repeated_original,
        imputation_median=med,
        imputation_scope="full_dataset",
    )
    final_candidates = _residual_anchored_derived(
        chemically_projected, repeated_source, derived_models
    )
    # Keep experiment controls fixed at the source value.
    if len(internal):
        final_candidates[:, internal] = repeated_source[:, internal]

    predicted = q3._prediction_bundle(predictor, final_candidates)
    raw_pred = np.asarray(predicted.get("raw", predicted.get("z")), float)
    _, upper_pred, interval_aware = q3._prediction_guard_from_bundle(predicted)
    source_pred_bundle = q3._prediction_bundle(predictor, source_x)
    source_raw = np.asarray(source_pred_bundle.get("raw", source_pred_bundle.get("z")), float)
    _, source_upper, source_has_interval = q3._prediction_guard_from_bundle(source_pred_bundle)

    sensory_idx = np.asarray(
        [
            j
            for j, name in enumerate(targets)
            if str(name).lower() in {x.lower() for x in q3.SENSORY_DEFECTS}
        ],
        int,
    )
    if len(sensory_idx) != 5:
        raise ValueError(f"Expected five Q1 proxy targets, found {targets[sensory_idx].tolist()}")
    n_per = int(candidates_per_source)
    source_for_candidate = np.repeat(np.arange(len(source_idx)), n_per)
    baseline_raw = source_raw[source_for_candidate]
    baseline_upper = np.asarray(source_upper)[source_for_candidate]
    raw_delta = raw_pred - baseline_raw
    upper_delta = upper_pred - baseline_upper
    raw_violations = raw_delta[:, sensory_idx] > TOL
    upper_violations = upper_delta[:, sensory_idx] > TOL
    n_raw = raw_violations.sum(axis=1)
    n_upper = upper_violations.sum(axis=1)
    n_union = (raw_violations | upper_violations).sum(axis=1)
    chemical_violations = np.zeros(len(final_candidates), int)
    for name in q3.DEFECTS:
        j = q3._find_feature(names, name)
        if j is not None:
            chemical_violations += (final_candidates[:, j] > repeated_source[:, j] + TOL).astype(
                int
            )
    movement = np.mean(np.abs(final_candidates - repeated_source) / scales, axis=1)
    internal_change = (
        np.max(np.abs(final_candidates[:, internal] - repeated_source[:, internal]), axis=1)
        if len(internal)
        else np.zeros(len(final_candidates))
    )
    z_candidate = q3._empirical_to_gaussian(final_candidates[:, transfer_idx], transfer_reference)
    candidate_distance = q3._latent_target_distance(
        z_candidate, ot_params["mu_target"], ot_params["cov_target"]
    )
    source_distance_repeated = source_distance[source_for_candidate]
    distance_reduction = source_distance_repeated - candidate_distance
    candidate_meta = pd.DataFrame(candidate_meta)
    candidate_meta["mean_abs_delta_training_scale"] = movement
    candidate_meta["source_target_mahalanobis"] = source_distance_repeated
    candidate_meta["candidate_target_mahalanobis"] = candidate_distance
    candidate_meta["target_distance_reduction"] = distance_reduction
    candidate_meta["raw_mean_violation_count"] = n_raw
    candidate_meta["upper_guard_violation_count"] = n_upper
    candidate_meta["union_sensory_violation_count"] = n_union
    candidate_meta["chemical_strict_violation_count"] = chemical_violations
    candidate_meta["internal_standard_max_abs_change"] = internal_change
    candidate_meta["q1_interval_aware"] = bool(source_has_interval and interval_aware)
    candidate_meta["candidate_feasible"] = (
        (n_raw == 0)
        & (n_upper == 0)
        & (chemical_violations == 0)
        & (internal_change <= TOL)
        & (distance_reduction > 1e-9)
        & (movement >= MOVEMENT_FLOOR)
    )
    for k, name in enumerate(targets[sensory_idx]):
        candidate_meta[f"raw_increase_{name}"] = raw_violations[:, k]
        candidate_meta[f"upper_increase_{name}"] = upper_violations[:, k]

    candidate_meta.to_csv(ARTIFACTS / "q3_feasible_design_candidates.csv", index=False)
    selected_rows = []
    summary_rows = []
    for i, beer in enumerate(source_beers):
        lo = i * n_per
        hi = lo + n_per
        group = candidate_meta.iloc[lo:hi].copy()
        feasible = group[group.candidate_feasible]
        if len(feasible):
            selected = feasible.sort_values(
                ["candidate_target_mahalanobis", "mean_abs_delta_training_scale", "candidate_id"],
                ascending=[True, False, True],
            ).iloc[0]
            global_ix = lo + int(selected.candidate_id)
            design = final_candidates[global_ix]
            status = "feasible_nonzero_design_found"
            selected_id = int(selected.candidate_id)
            selected_dist = float(selected.candidate_target_mahalanobis)
            selected_move = float(selected.mean_abs_delta_training_scale)
            selected_raw_viol = int(selected.raw_mean_violation_count)
            selected_upper_viol = int(selected.upper_guard_violation_count)
        else:
            design = source_x[i].copy()
            status = "no_feasible_candidate_source_retained"
            selected_id = -1
            selected_dist = float(source_distance[i])
            selected_move = 0.0
            selected_raw_viol = 0
            selected_upper_viol = 0
        source_design_row = {
            "beer": int(beer),
            "style": q3.SOURCE_STYLE,
            "design_method": "random_sparse_nonnegative_target_direction_residual_anchored",
            "design_status": status,
            "selected_candidate_id": selected_id,
            "n_candidates": n_per,
            "source_target_mahalanobis": float(source_distance[i]),
            "design_target_mahalanobis": selected_dist,
            "target_distance_reduction": float(source_distance[i] - selected_dist),
            "mean_abs_delta_training_scale": selected_move,
            "raw_mean_violation_count": selected_raw_viol,
            "upper_guard_violation_count": selected_upper_viol,
            "chemical_strict_violation_count": 0,
        }
        selected_rows.append({**source_design_row, **dict(zip(names, design))})
        summary_rows.append(
            {
                **source_design_row,
                "source_missing_feature_count": int(np.isnan(X[source_idx[i]]).sum()),
                "candidate_with_chemical_pass_count": int(
                    (group.chemical_strict_violation_count == 0).sum()
                ),
                "candidate_with_q1_mean_pass_count": int(
                    (group.raw_mean_violation_count == 0).sum()
                ),
                "candidate_with_q1_upper_pass_count": int(
                    (group.upper_guard_violation_count == 0).sum()
                ),
                "candidate_with_any_target_distance_reduction": int(
                    (group.target_distance_reduction > 1e-9).sum()
                ),
                "candidate_with_movement_floor": int(
                    (group.mean_abs_delta_training_scale >= MOVEMENT_FLOOR).sum()
                ),
                "candidate_feasible_count": int(group.candidate_feasible.sum()),
                "max_candidate_raw_violations": int(group.raw_mean_violation_count.max()),
                "max_candidate_upper_violations": int(group.upper_guard_violation_count.max()),
                "max_candidate_chemical_violations": int(
                    group.chemical_strict_violation_count.max()
                ),
                "best_distance_reduction_any_candidate": float(
                    group.target_distance_reduction.max()
                ),
            }
        )

    design_df = pd.DataFrame(selected_rows)
    summary_df = pd.DataFrame(summary_rows)
    design_df.to_csv(ARTIFACTS / "q3_feasible_design.csv", index=False)
    summary_df.to_csv(ARTIFACTS / "q3_feasible_design_search_summary.csv", index=False)

    selected_matrix = design_df[names].to_numpy(float)
    selected_prediction = q3._prediction_bundle(predictor, selected_matrix)
    source_prediction = q3._prediction_bundle(predictor, source_x)
    selected_raw = np.asarray(selected_prediction.get("raw", selected_prediction.get("z")), float)
    _, selected_upper, selected_interval = q3._prediction_guard_from_bundle(selected_prediction)
    profile = design_df[["beer", "style", "design_status", "selected_candidate_id"]].copy()
    for prefix, prediction in (("source_", source_prediction), ("after_", selected_prediction)):
        for key, value in prediction.items():
            arr = np.asarray(value)
            if arr.ndim == 2 and arr.shape == (len(design_df), len(targets)):
                for j, target in enumerate(targets):
                    profile[f"{prefix}{key}_{target}"] = arr[:, j]
    profile.to_csv(ARTIFACTS / "q3_feasible_design_full_sensory_profile.csv", index=False)
    sensory_rows = []
    for i, beer in enumerate(source_beers):
        for j in sensory_idx:
            raw_delta_value = float(selected_raw[i, j] - source_raw[i, j])
            upper_delta_value = float(selected_upper[i, j] - source_upper[i, j])
            sensory_rows.append(
                {
                    "beer": int(beer),
                    "defect": str(targets[j]),
                    "source_raw": float(source_raw[i, j]),
                    "design_raw": float(selected_raw[i, j]),
                    "raw_delta": raw_delta_value,
                    "source_guard_upper": float(source_upper[i, j]),
                    "design_guard_upper": float(selected_upper[i, j]),
                    "upper_delta": upper_delta_value,
                    "raw_nonincrease": bool(raw_delta_value <= TOL),
                    "upper_nonincrease": bool(upper_delta_value <= TOL),
                    "q1_interval_aware": bool(source_has_interval and selected_interval),
                    "proxy_only": True,
                }
            )
    pd.DataFrame(sensory_rows).to_csv(ARTIFACTS / "q3_feasible_design_sensory.csv", index=False)

    thresholds = q3._threshold_info(names)
    measurement = q3._source_measurement_audit_rows(
        X[source_idx], source_x, source_beers, names, med, "full_dataset_median"
    )
    measurement_df = pd.DataFrame(measurement)
    chemical_rows = []
    for i, beer in enumerate(source_beers):
        for defect in q3.DEFECTS:
            j = q3._find_feature(names, defect)
            if j is None:
                continue
            row = measurement_df[(measurement_df.beer == beer) & (measurement_df.defect == defect)]
            meta = row.iloc[0].to_dict() if len(row) else {}
            after = float(selected_matrix[i, j])
            source = float(source_x[i, j])
            chemical_rows.append(
                {
                    **meta,
                    "design_value": after,
                    "constraint_source_value": source,
                    "strict_model_scale_nonincrease": bool(after <= source + TOL),
                    "source_retained": bool(
                        design_df.iloc[i].design_status == "no_feasible_candidate_source_retained"
                    ),
                }
            )
    pd.DataFrame(chemical_rows).to_csv(
        ARTIFACTS / "q3_feasible_design_constraint_audit.csv", index=False
    )

    metadata = {
        "status": "complete",
        "seed": int(seed),
        "candidates_per_source": int(candidates_per_source),
        "total_candidates": int(len(candidate_meta)),
        "source_beers": source_beers.astype(int).tolist(),
        "direction_proposals": methods,
        "direction_mix": "one-hot proposal directions or Dirichlet nonnegative convex combinations",
        "coordinate_masks": MASK_DENSITIES.tolist(),
        "step_range": [0.15, 1.0],
        "movement_floor_mean_abs_training_scale": MOVEMENT_FLOOR,
        "chemical_constraint": "existing strict per-defect model-scale nonincrease projection",
        "sensory_constraint": "all five Q1 raw means and upper guards <= source + 1e-8",
        "target_distance": "full-data target-style shrunk-covariance Mahalanobis distance in Gaussian empirical-marginal space",
        "derived_update": "residual anchored f(x_new) + [x_source_derived - f(x_source)]",
        "outer_validation_modified": False,
        "main_q3_outputs_modified": False,
        "elapsed_seconds": float(time.perf_counter() - started),
        "n_feasible_sources": int((summary_df.candidate_feasible_count > 0).sum()),
        "n_sources_retained": int((summary_df.candidate_feasible_count == 0).sum()),
        "sensory_profile_file": "q3_feasible_design_full_sensory_profile.csv",
    }
    (ARTIFACTS / "q3_feasible_design_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
