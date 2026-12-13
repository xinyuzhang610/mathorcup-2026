
"""Question 2: chemical co-variation network and robust sensory drivers.

Run from the repository root with ``.venv/Scripts/python solution/q2.py``.
No official input is modified. Model evaluation is beer-level, style-stratified.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch
from catboost import CatBoostRegressor, Pool
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

import data

SEED = 20261027
N_SPLITS = 3
N_BOOT = int(os.environ.get("Q2_BOOTSTRAPS", "100"))
THREADS = 4
CAT_PARAMS = dict(
    loss_function="RMSE",
    iterations=260,
    depth=4,
    learning_rate=0.035,
    l2_leaf_reg=12.0,
    random_seed=SEED,
    thread_count=THREADS,
    verbose=False,
    allow_writing_files=False,
)
BOOT_TREES = 40
BETA = 6
ROOT = Path(data.ROOT)
TABLES = Path(data.TABLES)
FIGURES = Path(data.FIGURES)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
OUT = TABLES / "q2"
OUT.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "blue": "#24557A",
    "teal": "#299C95",
    "gold": "#D9A441",
    "red": "#C46A5A",
    "purple": "#806BA6",
    "gray": "#687782",
}


def _savefig(fig, name: str) -> None:
    """Use the shared figure writer when available; always keep PNG/PDF/SVG."""
    try:
        import common

        common.set_style()
        common.savefig(fig, name)
    except (ImportError, AttributeError, TypeError):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _dict_frame() -> pd.DataFrame:
    p = TABLES / "feature_dictionary.csv"
    if not p.exists():
        raise FileNotFoundError(f"Required role dictionary missing: {p}")
    d = pd.read_csv(p)
    text_cols = [c for c in d.columns if pd.api.types.is_string_dtype(d[c].dtype)]
    d[text_cols] = d[text_cols].fillna("")
    required = {"field_name", "display_name", "role"}
    if not required.issubset(d.columns):
        raise ValueError(f"feature_dictionary.csv needs {sorted(required)}")
    if d.field_name.duplicated().any():
        raise ValueError("feature_dictionary.field_name must be unique")
    return d


def _origin_label(role_evidence: str, origin_value: str | None = None) -> str:
    source = str(origin_value or "").strip()
    if source and source.lower() not in {"unknown", "nan", "none"}:
        return source
    evidence = str(role_evidence)
    if "origin_paper=" in evidence:
        return evidence.split("origin_paper=", 1)[1].strip()
    return "unknown / non-compound role"


# 依据特征字典检查候选资格，不重新推断字段角色。
def _ensure_candidate_eligibility() -> pd.DataFrame:
    """Validate the official role-based candidate list without reclassifying fields."""
    path = TABLES / "feature_dictionary.csv"
    d = _dict_frame()
    if "top3_eligible" not in d:
        d["top3_eligible"] = d["role"].astype(str).eq("compound")
    else:
        stored = d["top3_eligible"]
        if not pd.api.types.is_bool_dtype(stored):
            stored = stored.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        else:
            stored = stored.fillna(False)
        d["top3_eligible"] = stored.astype(bool)
    role_eligible = d["role"].astype(str).eq("compound")
    if not d["top3_eligible"].equals(role_eligible):
        raise ValueError(
            "Official top3_eligible must match role=compound; review feature_dictionary.csv"
        )
    if "top3_exclusion_reason" not in d:
        d["top3_exclusion_reason"] = ""
    d["top3_exclusion_reason"] = d["top3_exclusion_reason"].fillna("").astype(str)
    fallback = d["role_evidence"].fillna("").astype(str)
    empty_reason = ~d["top3_eligible"] & d["top3_exclusion_reason"].eq("")
    d.loc[empty_reason, "top3_exclusion_reason"] = fallback.loc[empty_reason]
    d.to_csv(path, index=False, encoding="utf-8-sig")
    return d


def _target_dictionary(target_names: list[str]) -> pd.DataFrame:
    """Resolve sensory-code labels from the author-provided names worksheet."""
    attachment = Path(data._attachment_dir())
    source = pd.read_excel(attachment / "8.xlsx", sheet_name="Sensory names")
    source = source[
        source["dataset"].astype(str).str.contains("Trained panel", case=False, na=False)
    ]
    if "CleanName_PanelFeedback" not in source.columns:
        raise ValueError("Sensory names sheet lacks CleanName_PanelFeedback")
    lookup = dict(zip(source["R_name"].astype(str), source["CleanName_PanelFeedback"].astype(str)))
    rows = [
        {
            "target": str(t),
            "display_name": lookup.get(str(t), str(t)),
            "mapping_source": "official attachment 8.xlsx / Sensory names",
        }
        for t in target_names
    ]
    return pd.DataFrame(rows)


def _spearman_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Pairwise-complete Spearman rho; independently matches attachment 2."""
    rho = X.corr(method="spearman", min_periods=3).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    arr = rho.to_numpy(copy=True)
    np.fill_diagonal(arr, 1.0)
    return pd.DataFrame(arr, index=rho.index, columns=rho.columns)


def _find_attachment2() -> Path | None:
    # Share the central data resolver so MATHORCUP_DATA_DIR portable runs work.
    try:
        expected = Path(data._attachment_dir()) / "2.csv"
        if expected.exists():
            return expected
    except (AttributeError, FileNotFoundError):
        pass
    incoming = ROOT / "incoming"
    if incoming.exists():
        for p in incoming.glob("**/赛道A初赛/附件/2.csv"):
            return p
    return None


def _read_reference_corr(
    names: list[str], dictionary: pd.DataFrame
) -> tuple[pd.DataFrame | None, str]:
    path = _find_attachment2()
    if path is None:
        return None, "attachment 2 not found"
    raw = pd.read_csv(path, index_col=0)
    raw.index = raw.index.astype(str).str.strip()
    raw.columns = raw.columns.astype(str).str.strip()
    aliases = {}
    for _, row in dictionary.iterrows():
        aliases[str(row.display_name).strip()] = str(row.field_name).strip()
        aliases[str(row.field_name).strip()] = str(row.field_name).strip()
    # Some exported cells contain Excel's leading apostrophe or whitespace.
    raw.index = [aliases.get(x.lstrip("'"), x.lstrip("'")) for x in raw.index]
    raw.columns = [aliases.get(x.lstrip("'"), x.lstrip("'")) for x in raw.columns]
    common = [n for n in names if n in raw.index and n in raw.columns]
    if len(common) < 0.9 * len(names):
        return None, f"only {len(common)}/{len(names)} correlation labels mapped"
    return raw.loc[common, common].apply(
        pd.to_numeric, errors="coerce"
    ), f"mapped {len(common)}/{len(names)}"


# 以相关关系构建网络并提取化合物模块。
def _network(rho: pd.DataFrame, beta: int = BETA):
    # Signed soft threshold: only positive co-variation contributes to modules.
    # Negative correlations remain in the saved rho table and are reported separately.
    r = rho.to_numpy(float)
    adjacency = np.maximum(0.0, (1.0 + r) / 2.0) ** beta
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    # Signed TOM shared-neighbour similarity.
    common = adjacency @ adjacency
    denom = np.minimum.outer(degree, degree) + 1.0 - adjacency
    tom = np.divide(common + adjacency, denom, out=np.zeros_like(common), where=denom > 0)
    np.fill_diagonal(tom, 1.0)
    names = list(rho.index)
    graph = nx.Graph()
    graph.add_nodes_from(names)
    # Keep a sparse, reproducible graph for community detection and visualization.
    upper = tom[np.triu_indices_from(tom, 1)]
    cutoff = max(0.08, float(np.quantile(upper, 0.90)))
    for i in range(len(names)):
        for j in range(i):
            if tom[i, j] >= cutoff and rho.iat[i, j] > 0:
                graph.add_edge(
                    names[i], names[j], weight=float(tom[i, j]), rho=float(rho.iat[i, j])
                )
    if graph.number_of_edges():
        communities = list(
            nx.community.louvain_communities(graph, weight="weight", seed=SEED, resolution=1.0)
        )
    else:
        communities = [{n} for n in names]
    communities.sort(key=lambda s: (-len(s), min(s)))
    membership = {
        name: f"M{i + 1:02d}" for i, members in enumerate(communities) for name in members
    }
    return adjacency, tom, graph, membership, cutoff


# 在各外层训练折重建网络，比较模块保持情况。
def _network_fold_preservation(
    X: pd.DataFrame, styles: np.ndarray, rho_full: pd.DataFrame, membership_full: dict[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild chemical networks on each outer-training fold and compare partitions."""
    rows, matches = [], []
    names = list(X.columns)
    upper = np.triu_indices(len(names), 1)
    full_vector = rho_full.to_numpy()[upper]
    full_same = np.equal.outer(
        np.array([membership_full[n] for n in names]), np.array([membership_full[n] for n in names])
    )[upper]
    for fold, (tr, _) in enumerate(_outer_splits(styles)):
        rho_train = _spearman_matrix(X.iloc[tr])
        _, _, g_train, m_train, cutoff_train = _network(rho_train, BETA)
        labels_full = [membership_full[n] for n in names]
        labels_train = [m_train[n] for n in names]
        rho_vec = rho_train.to_numpy()[upper]
        rho_similarity = (
            float(np.corrcoef(full_vector, rho_vec)[0, 1]) if np.std(rho_vec) > 0 else np.nan
        )
        train_same = np.equal.outer(np.array(labels_train), np.array(labels_train))[upper]
        inter = int(np.logical_and(full_same, train_same).sum())
        union = int(np.logical_or(full_same, train_same).sum())
        rows.append(
            {
                "fold": fold,
                "n_train_beers": len(tr),
                "n_features": len(names),
                "ari_vs_full_network": float(adjusted_rand_score(labels_full, labels_train)),
                "coassignment_jaccard_vs_full": inter / max(1, union),
                "rho_upper_triangle_correlation": rho_similarity,
                "n_train_modules": len(set(labels_train)),
                "n_train_edges": g_train.number_of_edges(),
                "train_tom_cutoff": cutoff_train,
            }
        )
        full_groups = {m: {n for n in names if membership_full[n] == m} for m in set(labels_full)}
        fold_groups = {m: {n for n in names if m_train[n] == m} for m in set(labels_train)}
        for fm, fs in sorted(full_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(fs) < 5:
                continue
            candidates = [
                (len(fs & ts) / max(1, len(fs | ts)), tm, ts) for tm, ts in fold_groups.items()
            ]
            jac, tm, ts = max(candidates, key=lambda x: x[0])
            matches.append(
                {
                    "fold": fold,
                    "full_module": fm,
                    "full_size": len(fs),
                    "matched_train_module": tm,
                    "train_size": len(ts),
                    "member_jaccard": jac,
                    "shared_members": len(fs & ts),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(matches)


def _cat_model(params: dict | None = None) -> CatBoostRegressor:
    args = CAT_PARAMS.copy()
    if params:
        args.update(params)
    return CatBoostRegressor(**args)


def _outer_splits(styles: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Use the shared, auditable primary split; fall back only during setup."""
    path = Path(data.ARTIFACTS) / "splits.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            folds = [
                (z[f"train_{i}"].astype(int), z[f"test_{i}"].astype(int)) for i in range(N_SPLITS)
            ]
        for tr, te in folds:
            if len(np.intersect1d(tr, te)) or len(np.union1d(tr, te)) != len(styles):
                raise ValueError("Shared split artifact is not a valid row partition")
        return folds
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    dummy = np.zeros((len(styles), 1))
    return list(splitter.split(dummy, styles))


# 按共享外层划分拟合模型并保存折外预测。
def _fit_cv(
    X: pd.DataFrame, Y: pd.DataFrame, styles: np.ndarray, feature_names: list[str], tag: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    preds, importances, fold_models = [], [], []
    for fold, (tr, te) in enumerate(_outer_splits(styles)):
        for ti, target in enumerate(Y.columns):
            model = _cat_model()
            xtr = X.iloc[tr]
            xte = X.iloc[te]
            ytr = Y.iloc[tr, ti].to_numpy(dtype=float)
            model.fit(xtr, ytr, verbose=False)
            if list(model.feature_names_) != list(feature_names):
                raise ValueError(
                    f"CatBoost input feature contract mismatch in {tag}: {len(model.feature_names_)} != {len(feature_names)}"
                )
            yp = model.predict(xte)
            for idx, truth, pred in zip(te, Y.iloc[te, ti], yp):
                preds.append(
                    {
                        "tag": tag,
                        "fold": fold,
                        "target": target,
                        "style": str(styles[idx]),
                        "row": int(idx),
                        "observed": float(truth),
                        "predicted": float(pred),
                    }
                )
            # TreeSHAP values are computed only on the held-out fold.
            pool = Pool(xte, label=Y.iloc[te, ti].to_numpy(dtype=float))
            sv = model.get_feature_importance(pool, type="ShapValues")
            mean_abs = np.mean(np.abs(sv[:, :-1]), axis=0)
            for fname, val in zip(feature_names, mean_abs):
                importances.append(
                    {
                        "tag": tag,
                        "fold": fold,
                        "target": target,
                        "feature": fname,
                        "importance": float(val),
                        "method": "heldout_mean_abs_TreeSHAP",
                    }
                )
            fold_models.append(
                {
                    "tag": tag,
                    "fold": fold,
                    "target": target,
                    "model": model,
                    "test_idx": te.copy(),
                    "train_idx": tr.copy(),
                }
            )
    return pd.DataFrame(preds), pd.DataFrame(importances), pd.DataFrame(fold_models)


def _score_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (tag, target), g in pred.groupby(["tag", "target"], sort=False):
        records.append(
            {
                "tag": tag,
                "target": target,
                "n_oof": len(g),
                "R2": r2_score(g.observed, g.predicted),
                "RMSE": mean_squared_error(g.observed, g.predicted) ** 0.5,
                "MAE": mean_absolute_error(g.observed, g.predicted),
            }
        )
    return pd.DataFrame(records)


# 对模块进行置换，衡量预测误差的变化。
def _module_permutation(
    models: pd.DataFrame,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    styles: np.ndarray,
    membership: dict[str, str],
) -> pd.DataFrame:
    """Out-of-fold R2 loss after shuffling whole co-variation modules."""
    groups: dict[str, list[str]] = {}
    for feature, module in membership.items():
        if feature in X.columns:
            groups.setdefault(module, []).append(feature)
    records = []
    for item in models.to_dict("records"):
        te = item["test_idx"]
        target = item["target"]
        model = item["model"]
        xbase = X.iloc[te].copy()
        y = Y.iloc[te][target].to_numpy(float)
        base = r2_score(y, model.predict(xbase))
        rng = np.random.default_rng(SEED + item["fold"] * 1009 + list(Y.columns).index(target))
        for module, cols in groups.items():
            xperm = xbase.copy()
            ix = rng.permutation(len(xperm))
            xperm.loc[:, cols] = xperm.iloc[ix][cols].to_numpy()
            drop = base - r2_score(y, model.predict(xperm))
            records.append(
                {
                    "tag": item["tag"],
                    "fold": item["fold"],
                    "target": target,
                    "module": module,
                    "n_features": len(cols),
                    "r2_drop": float(drop),
                }
            )
    return pd.DataFrame(records)


# 单次重采样拟合用于统计候选重要性的稳定性。
def _bootstrap_one_replicate(
    rep: int,
    x_values: np.ndarray,
    y_values: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    style_groups: list[np.ndarray],
    compound_indices: np.ndarray,
    seed: int,
    trees: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """One deterministic stratified beer bootstrap; safe to dispatch to loky."""
    rng = np.random.default_rng(seed + rep)
    draw = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in style_groups])
    xdraw = pd.DataFrame(x_values[draw], columns=feature_names)
    medians = xdraw.median(axis=0, numeric_only=True)
    xdraw = xdraw.fillna(medians).fillna(0.0)
    rows = []
    feature_count = len(feature_names)
    for ti, target in enumerate(target_names):
        model = ExtraTreesRegressor(
            n_estimators=trees,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=False,
            random_state=seed + 31 * rep + ti,
            n_jobs=1,
        )
        model.fit(xdraw, y_values[draw, ti])
        imp = model.feature_importances_
        order = np.argsort(-imp, kind="stable")
        rank = np.empty(feature_count, dtype=np.int32)
        rank[order] = np.arange(1, feature_count + 1)
        ci = compound_indices
        corder = np.argsort(-imp[ci], kind="stable")
        crank = np.empty(len(ci), dtype=np.int32)
        crank[corder] = np.arange(1, len(ci) + 1)
        rank_by_idx = {int(ix): int(rk) for ix, rk in zip(ci, crank)}
        for k, name in enumerate(feature_names):
            rc = rank_by_idx.get(k, None)
            rows.append(
                {
                    "bootstrap": rep,
                    "target": target,
                    "feature": name,
                    "importance": float(imp[k]),
                    "rank": int(rank[k]),
                    "top3_all_features": bool(rank[k] <= 3),
                    "rank_compounds": rc,
                    "top3_compounds": bool(rc is not None and rc <= 3),
                    "method": "ExtraTrees_MDI",
                }
            )
    return pd.DataFrame.from_records(rows), draw.astype(np.int32)


def _make_figures(
    rho: pd.DataFrame,
    tom: np.ndarray,
    graph: nx.Graph,
    membership: dict[str, str],
    names: list[str],
    feature_dict: pd.DataFrame,
    importance: pd.DataFrame,
    boot_summary: pd.DataFrame,
    scores: pd.DataFrame,
    module_perm: pd.DataFrame,
    all_vs_compound: pd.DataFrame,
    bootstrap: pd.DataFrame,
    beta_sensitivity: pd.DataFrame,
    shap_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    draw_network_figures: bool = True,
) -> None:
    import common

    sns.set_theme(style="white", context="paper", font_scale=1.05)
    common.set_style()  # set after seaborn so Chinese font and editable text are retained
    target_dict_path = OUT / "q2_target_dictionary.csv"
    if target_dict_path.exists():
        target_labels = pd.read_csv(target_dict_path).set_index("target").display_name.to_dict()
    else:
        target_labels = {}
    modules = [membership[n] for n in names]
    order = np.argsort(modules)
    # fig14: large communities occupy a 2x3 grid; singleton communities have
    # their own compact strip so all 231 nodes remain visible without merging.
    comms = sorted(set(membership.values()), key=lambda c: (-sum(m == c for m in modules), c))
    module_members = {c: [n for n in names if membership[n] == c] for c in comms}
    main_comms = comms[:6]
    singleton_comms = [c for c in comms if len(module_members[c]) == 1]
    module_center = {
        c: (x, y)
        for c, x, y in zip(
            main_comms, [0.0, 3.55, 7.1, 0.0, 3.55, 7.1], [2.45, 2.45, 2.45, -1.35, -1.35, -1.35]
        )
    }
    pos = {}
    radii = {}
    for i, c in enumerate(main_comms):
        members = module_members[c]
        radius = 0.68 if len(members) <= 2 else 1.42
        radii[c] = radius
        sub = graph.subgraph(members)
        if len(members) == 1:
            local = {members[0]: np.zeros(2)}
        elif len(members) == 2:
            local = {members[0]: np.array([-0.2, 0.0]), members[1]: np.array([0.2, 0.0])}
        else:
            local = nx.spring_layout(
                sub,
                seed=SEED + i,
                weight="weight",
                iterations=120,
                scale=1.0,
                center=(0, 0),
                k=0.34,
            )
            max_radius = max(np.linalg.norm(xy) for xy in local.values()) or 1.0
            local = {n: xy / max_radius * radius * 0.88 for n, xy in local.items()}
        cx, cy = module_center[c]
        pos.update({n: (cx + float(xy[0]), cy + float(xy[1])) for n, xy in local.items()})
    for i, c in enumerate(singleton_comms):
        row, col = divmod(i, 12)
        pos[module_members[c][0]] = (-1.35 + 0.86 * col, -3.25 - 0.86 * row)
        radii[c] = 0.17

    node_meta = feature_dict.set_index("field_name")

    def origin(feature):
        role_value = str(node_meta.loc[feature].get("role", "unknown"))
        if role_value == "compound":
            source_group = str(node_meta.loc[feature].get("origin", "Others"))
            return (
                source_group
                if source_group in {"Hops", "Malt", "Spices", "Wild flora", "Yeast"}
                else "Others"
            )
        return "Physical/derived/internal"

    origins = {n: origin(n) for n in names}
    origin_levels = sorted(set(origins.values()))
    origin_colors = dict(
        zip(origin_levels, sns.color_palette("colorblind", n_colors=len(origin_levels)))
    )

    internal_edges, external_edges = {}, []
    for c in main_comms:
        members = module_members[c]
        edges = [
            (u, v, d)
            for u, v, d in graph.edges(data=True)
            if membership[u] == c and membership[v] == c
        ]
        edges.sort(key=lambda e: e[2].get("weight", 0), reverse=True)
        keep = max(20, int(1.15 * len(members)))
        internal_edges[c] = edges[:keep]
    for u, v, d in graph.edges(data=True):
        if membership[u] != membership[v]:
            external_edges.append((u, v, d))
    external_edges.sort(key=lambda e: e[2].get("weight", 0), reverse=True)
    external_edges = external_edges[:60]

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(left=0.025, right=0.84, top=0.91, bottom=0.04)
    # Low-opacity circles keep community boundaries visible without hiding nodes.
    for c in main_comms:
        members = module_members[c]
        cx, cy = module_center[c]
        ax.add_patch(
            plt.Circle(
                (cx, cy),
                radii[c],
                facecolor="#EAF0F3",
                edgecolor="#778894",
                linewidth=0.85,
                alpha=0.42,
                zorder=0,
            )
        )
        ax.text(
            cx,
            cy + radii[c] + 0.10,
            f"{c} · n={len(members)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#334957",
        )
    for edges in internal_edges.values():
        for u, v, d in edges:
            ax.plot(
                [pos[u][0], pos[v][0]],
                [pos[u][1], pos[v][1]],
                color="#73838C",
                alpha=0.11,
                linewidth=0.25 + 0.8 * d.get("weight", 0),
                zorder=1,
            )
    for idx, (u, v, d) in enumerate(external_edges):
        rad = ((idx % 13) - 6) * 0.055
        patch = FancyArrowPatch(
            pos[u],
            pos[v],
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad:.3f}",
            color=PALETTE["gold"],
            alpha=0.075,
            linewidth=0.3 + 0.5 * d.get("weight", 0),
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(patch)
    weighted_degree = dict(graph.degree(weight="weight"))
    node_sizes = [12 + 9 * np.sqrt(max(weighted_degree[n], 0)) for n in names]
    for level in origin_levels:
        ns = [n for n in names if origins[n] == level]
        ax.scatter(
            [pos[n][0] for n in ns],
            [pos[n][1] for n in ns],
            s=[node_sizes[names.index(n)] for n in ns],
            color=[origin_colors[level]],
            edgecolors="white",
            linewidths=0.35,
            label=level,
            zorder=3,
        )
    # Label only a few high-degree hubs, avoiding a wall of overlapping variable names.
    labeled = []
    for c in main_comms[:5]:
        members = module_members[c]
        if len(members) < 4:
            continue
        hub = max(members, key=lambda n: weighted_degree.get(n, 0))
        if weighted_degree.get(hub, 0) > 0:
            labeled.append(hub)
    labeled = sorted(set(labeled), key=lambda n: weighted_degree.get(n, 0), reverse=True)[:8]
    display = node_meta["display_name"].to_dict()
    for n in labeled:
        c = membership[n]
        ax.text(
            pos[n][0],
            pos[n][1] + 0.16,
            str(display.get(n, n)),
            ha="center",
            va="bottom",
            fontsize=6.2,
            bbox={"boxstyle": "round,pad=.16", "fc": "white", "ec": "#C7D0D5", "alpha": 0.9},
            zorder=4,
        )
    for c in singleton_comms:
        n = module_members[c][0]
        x, y = pos[n]
        ax.add_patch(
            plt.Circle(
                (x, y),
                radii[c],
                facecolor="#EAF0F3",
                edgecolor="#A3AFB6",
                linewidth=0.55,
                alpha=0.5,
                zorder=0,
            )
        )
        ax.text(x, y + 0.2, f"{c} n=1", ha="center", va="bottom", fontsize=4.8, color="#455A64")
    ax.legend(
        title="来源/角色", ncol=1, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5)
    )
    ax.set_title(
        f"231项理化属性的社区分离网络（β={BETA}，TOM阈值={graph.graph.get('cutoff', np.nan):.4f}）"
    )
    ax.text(
        0.01,
        0.015,
        f"大模块内仅显示较强边；跨模块显示最强{len(external_edges)}条。底部单点模块各自保留n=1标记。完整231×231相关/TOM见表；共变不代表因果。",
        transform=ax.transAxes,
        fontsize=7.2,
    )
    ax.set_xlim(-1.85, 8.95)
    ax.set_ylim(-4.55, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")
    if draw_network_figures:
        _savefig(fig, "fig14_q2_network")
    else:
        plt.close(fig)

    # fig15: TOM and rho overview, fields sorted by community.
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        rho.iloc[order, order],
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "Spearman ρ"},
        ax=ax,
    )
    ax.set_title("理化变量秩相关矩阵（按TOM社区排序）")
    if draw_network_figures:
        _savefig(fig, "fig15_q2_corr_heatmap")
    else:
        plt.close(fig)

    # fig16: stable compound candidates across all target/replicate pairs.
    top = boot_summary.sort_values(["top3_frequency", "mean_importance"], ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    if len(top):
        show = top.sort_values("top3_frequency")
        labels = [
            f"{target_labels.get(str(t), str(t))} · {c}"
            for t, c in zip(show.target, show.display_name)
        ]
        ax.barh(labels, show.top3_frequency, color=PALETTE["teal"])
    ax.set_xlabel("该感官目标内分层Bootstrap进入Top-3的比例")
    ax.set_title("各目标的稳定候选化合物入选频率")
    _savefig(fig, "fig16_q2_top3_frequency")

    # fig17: all 50 sensory targets against the 12 most frequently selected candidates.
    _plot_fig17(boot_summary, list(target_labels))

    # fig18: SHAP individual effects vs grouped module permutation drops.
    shp = importance.groupby("feature").importance.mean().rename("mean_abs_shap")
    perm = module_perm.groupby("module").r2_drop.mean().rename("mean_oof_r2_drop")
    fdict = feature_dict.set_index("field_name")
    fmap = {f: membership.get(f, "NA") for f in shp.index}
    module_shap = shp.groupby(pd.Series(fmap)).sum().rename("module_shap")
    comp = pd.concat([module_shap, perm], axis=1).dropna()
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(comp):
        ax.scatter(
            comp.module_shap, comp.mean_oof_r2_drop, color="#AEB8BE", alpha=0.48, s=22, zorder=1
        )
        labeled = comp.nlargest(5, "module_shap")
        ax.scatter(
            labeled.module_shap,
            labeled.mean_oof_r2_drop,
            color=PALETTE["purple"],
            alpha=0.95,
            edgecolors="white",
            linewidths=0.5,
            s=48,
            zorder=2,
        )
        for m, r in labeled.iterrows():
            ax.annotate(
                m,
                (r.module_shap, r.mean_oof_r2_drop),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.3},
            )
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvline(0, color="gray", lw=0.7)
    ax.set(
        xlabel="模块内 held-out mean |SHAP| 之和",
        ylabel="整模块置换导致的 OOF R²下降",
        title="模型归因与模块置换的交叉核验",
    )
    _savefig(fig, "fig18_q2_method_agreement")

    # fig19: representative held-out SHAP values against raw measurements.
    comp_names = set(feature_dict.loc[feature_dict.role.eq("compound"), "field_name"].astype(str))
    if len(shap_rows):
        reps = (
            shap_rows.groupby(["target", "feature"])
            .shap.apply(lambda s: float(np.mean(np.abs(s))))
            .rename("mean_abs_shap")
            .reset_index()
            .sort_values("mean_abs_shap", ascending=False)
        )
        selected = reps.drop_duplicates("target").head(3)
    else:
        selected = pd.DataFrame(columns=["target", "feature"])
    fig, axes = plt.subplots(
        1, max(1, len(selected)), figsize=(5 * max(1, len(selected)), 4), squeeze=False
    )
    for ax, row in zip(axes.ravel(), selected.itertuples()):
        z = shap_rows[(shap_rows.target == row.target) & (shap_rows.feature == row.feature)]
        if len(z):
            ax.scatter(z.value, z.shap, s=14, alpha=0.6, c=PALETTE["blue"])
            ax.axhline(0, color="gray", lw=0.7)
        ax.set(
            title=f"{row.target}\n{row.feature}", xlabel="原始浓度/理化值", ylabel="held-out SHAP"
        )
    fig.suptitle("代表目标的化合物贡献（模型解释，不作因果解释）")
    _savefig(fig, "fig19_q2_shap_examples")

    # fig20: performance and confounding sensitivity of compound-only models.
    fig, ax = plt.subplots(figsize=(10, 6))
    pm = predictions[predictions.tag.isin(["chemistry", "style_adjusted"])].copy()
    pm["abs_error"] = np.abs(pm.observed - pm.predicted)
    sm = pm.groupby(["tag", "style"], as_index=False).abs_error.mean()
    piv = sm.pivot(index="style", columns="tag", values="abs_error")
    piv = piv.reindex(piv.mean(axis=1).sort_values().index)
    if len(piv):
        xx = np.arange(len(piv))
        width = 0.38
        if "chemistry" in piv:
            ax.barh(
                xx - width / 2,
                piv.chemistry,
                height=width,
                label="化学全变量",
                color=PALETTE["blue"],
            )
        if "style_adjusted" in piv:
            ax.barh(
                xx + width / 2,
                piv.style_adjusted,
                height=width,
                label="加风格控制",
                color=PALETTE["gold"],
            )
        ax.set_yticks(xx, piv.index)
    ax.set(xlabel="按风格汇总的OOF MAE（z分）", title="风格调整前后的留出误差")
    ax.legend(frameon=False)
    _savefig(fig, "fig20_q2_style_confounding")

    # fig21: bootstrap rank convergence for top candidates.
    if len(bootstrap):
        eligible_names = set(
            feature_dict.loc[feature_dict["top3_eligible"], "field_name"].astype(str)
        )
        boot_flag = (
            "top3_candidates" if "top3_candidates" in bootstrap.columns else "top3_compounds"
        )
        boot_specific = bootstrap[bootstrap.feature.isin(eligible_names)].copy()
        boot_specific["display_name"] = boot_specific.feature.map(
            feature_dict.set_index("field_name").display_name.to_dict()
        )
        running = []
        n_boot_available = len(boot_specific.bootstrap.unique())
        for n in sorted(set([10, 20, 40, 60, 80, n_boot_available])):
            ss = boot_specific[boot_specific.bootstrap < n]
            fr = ss.groupby(["feature", "display_name"])[boot_flag].mean().nlargest(8)
            running.extend(
                {"n_boot": n, "feature": k[0], "display_name": k[1], "frequency": v}
                for k, v in fr.items()
            )
        run = pd.DataFrame(running)
        fig, ax = plt.subplots(figsize=(9, 6))
        for f, g in run.groupby("feature"):
            label = str(g.display_name.iloc[0])
            ax.plot(g.n_boot, g.frequency, marker="o", ms=3, label=label)
        ax.set(
            xlabel="分层Bootstrap次数",
            ylabel="跨感官目标宏平均Top-3入选率",
            ylim=(0, 1),
            title="候选宏平均稳定性随重采样次数收敛",
        )
        ax.legend(fontsize=7, ncol=2, frameon=False)
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "Bootstrap结果缺失", ha="center")
        ax.axis("off")
    _savefig(fig, "fig21_q2_bootstrap_convergence")

    # fig22: soft-threshold module sensitivity.
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(beta_sensitivity):
        for beta, g in beta_sensitivity.groupby("beta"):
            ax.plot(g.n_modules, g.mean_module_size, marker="o", label=f"β={beta}")
        ax.set(xlabel="TOM社区数", ylabel="平均社区大小", title="软阈值参数对网络模块划分的敏感性")
        ax.legend(frameon=False)
    _savefig(fig, "fig22_q2_network_sensitivity")


def _plot_fig17(boot_summary: pd.DataFrame, target_order: list[str]) -> None:
    """Draw the full-target, compact-candidate stability heatmap."""
    import common

    sns.set_theme(style="white", context="paper", font_scale=1.0)
    common.set_style()
    display = (
        boot_summary[["feature", "display_name"]]
        .drop_duplicates("feature")
        .set_index("feature")["display_name"]
    )
    candidate_order = (
        boot_summary.groupby("feature")
        .top3_frequency.mean()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    matrix = (
        boot_summary.pivot(index="target", columns="feature", values="top3_frequency")
        .reindex(index=target_order, columns=candidate_order)
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(7.4, 10.6))
    sns.heatmap(
        matrix,
        cmap="mako",
        vmin=0,
        vmax=1,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "该目标内Bootstrap Top-3频率", "shrink": 0.78},
        ax=ax,
    )
    short_targets = [str(target).replace("_", " ") for target in matrix.index]
    candidate_labels = [str(display.loc[feature]) for feature in matrix.columns]
    ax.set_yticklabels(short_targets, rotation=0, fontsize=9)
    ax.set_xticklabels(
        candidate_labels, rotation=60, ha="right", rotation_mode="anchor", fontsize=9
    )
    ax.set_title("50项感官目标 × 宏平均频率最高的12种具体化合物", pad=12)
    ax.set_xlabel(f"12候选展示；完整{boot_summary.feature.nunique()}个候选见逐目标结果表")
    ax.set_ylabel("感官目标字段")
    fig.tight_layout()
    _savefig(fig, "fig17_q2_target_substitution")


def redraw_fig17_from_saved() -> None:
    """Redraw only figure 17 from the completed Bootstrap summary; no refits."""
    import common

    common.set_style()
    target_path = OUT / "q2_target_dictionary.csv"
    if not target_path.is_file():
        raise FileNotFoundError(f"Q2 target dictionary missing: {target_path}")
    target_order = pd.read_csv(target_path)["target"].astype(str).tolist()
    boot_summary = pd.read_csv(OUT / "q2_bootstrap_top3_compounds.csv")
    if boot_summary["target"].nunique() != 50:
        raise ValueError("Bootstrap summary must contain all 50 sensory targets")
    _plot_fig17(boot_summary, target_order)
    print("Q2 figure 17 redrawn from saved Bootstrap summary; no model refits", flush=True)


def run() -> None:
    started = time.perf_counter()
    bundle = data.load_data()
    X = pd.DataFrame(
        np.asarray(bundle["X_raw"], dtype=float), columns=list(map(str, bundle["feature_names"]))
    )
    Y = pd.DataFrame(
        np.asarray(bundle["y_z"], dtype=float), columns=list(map(str, bundle["target_names"]))
    )
    styles = np.asarray(bundle["styles"]).astype(str)
    _target_dictionary(list(Y.columns)).to_csv(OUT / "q2_target_dictionary.csv", index=False)
    feature_dict = _ensure_candidate_eligibility()
    missing = set(X.columns) - set(feature_dict.field_name.astype(str))
    if missing:
        raise ValueError(
            f"Role dictionary missing {len(missing)} input fields: {sorted(missing)[:8]}"
        )
    candidate_features = (
        feature_dict.loc[feature_dict["top3_eligible"].astype(bool), "field_name"]
        .astype(str)
        .tolist()
    )
    if not candidate_features:
        raise ValueError("No features have role=compound; review feature_dictionary.csv")

    # Full network includes all 231 fields; supervised models retain physical/derived controls.
    rho = _spearman_matrix(X)
    ref, ref_msg = _read_reference_corr(list(X.columns), feature_dict)
    corr_check = {"reference": ref_msg, "n_fields": len(X.columns)}
    if ref is not None:
        common = [n for n in rho.index if n in ref.index and n in ref.columns]
        delta = (rho.loc[common, common] - ref.loc[common, common]).abs().to_numpy()
        corr_check.update(
            n_matched=len(common),
            max_abs_error=float(np.nanmax(delta)),
            mean_abs_error=float(np.nanmean(delta)),
        )
    rho.to_csv(OUT / "q2_spearman_all231.csv", index_label="feature")
    with open(OUT / "q2_correlation_verification.json", "w", encoding="utf-8") as f:
        json.dump(corr_check, f, ensure_ascii=False, indent=2)

    adj, tom, graph, membership, cutoff = _network(rho, BETA)
    graph.graph["cutoff"] = cutoff
    fold_network, fold_module_matches = _network_fold_preservation(X, styles, rho, membership)
    fold_network.to_csv(OUT / "q2_network_fold_preservation.csv", index=False)
    fold_module_matches.to_csv(OUT / "q2_network_fold_module_matches.csv", index=False)
    mod_rows = []
    for name in X.columns:
        row = feature_dict.set_index("field_name").loc[name]
        mod_rows.append(
            {
                "feature": name,
                "display_name": row.display_name,
                "role": row.role,
                "module": membership[name],
                "degree": float(graph.degree(name, weight="weight")),
                "mean_abs_rho": float(np.nanmean(np.abs(rho.loc[name].drop(name)))),
            }
        )
    pd.DataFrame(mod_rows).to_csv(OUT / "q2_network_modules.csv", index=False)
    pd.DataFrame(tom, index=X.columns, columns=X.columns).to_csv(
        OUT / "q2_tom_beta6.csv", index_label="feature"
    )

    # Network parameter sensitivity: same data, beta changes only; no prediction claims.
    sens = []
    module_sets = {}
    for beta in [4, 6, 8]:
        _, _, g, m, c = _network(rho, beta)
        module_sets[beta] = m
        sizes = pd.Series(m).value_counts()
        sens.append(
            {
                "beta": beta,
                "n_modules": len(sizes),
                "mean_module_size": sizes.mean(),
                "median_module_size": sizes.median(),
                "edge_threshold_tom": c,
                "n_edges": g.number_of_edges(),
            }
        )
    beta_sensitivity = pd.DataFrame(sens)
    beta_sensitivity.to_csv(OUT / "q2_network_parameter_sensitivity.csv", index=False)

    # Full chemistry and explicit style-adjusted OOF models; compound-only is a sensitivity check.
    style_dummies = pd.get_dummies(
        pd.Series(styles, name="beer_style"), prefix="style", dtype=float
    )
    Xstyle = pd.concat([X.reset_index(drop=True), style_dummies.reset_index(drop=True)], axis=1)
    pred_all, shap_all, models_all = _fit_cv(X, Y, styles, list(X.columns), "chemistry")
    pred_adj, shap_adj, models_adj = _fit_cv(
        Xstyle, Y, styles, list(Xstyle.columns), "style_adjusted"
    )
    pred_comp, shap_comp, models_comp = _fit_cv(
        X[candidate_features], Y, styles, candidate_features, "compound_only"
    )
    predictions = pd.concat([pred_all, pred_adj, pred_comp], ignore_index=True)
    importance = pd.concat([shap_all, shap_adj, shap_comp], ignore_index=True)
    scores = _score_predictions(predictions)
    predictions.to_csv(OUT / "q2_oof_predictions.csv", index=False)
    scores.to_csv(OUT / "q2_target_model_metrics.csv", index=False)
    importance.to_csv(OUT / "q2_feature_importance_all_methods.csv", index=False)

    # Module-level permutation validates that correlated blocks matter out of fold.
    module_perm_all = _module_permutation(models_all, X, Y, styles, membership)
    module_perm_adj = _module_permutation(models_adj, Xstyle, Y, styles, membership)
    module_perm_comp = _module_permutation(
        models_comp,
        X[candidate_features],
        Y,
        styles,
        {k: v for k, v in membership.items() if k in candidate_features},
    )
    module_perm = pd.concat([module_perm_all, module_perm_adj, module_perm_comp], ignore_index=True)
    module_perm.to_csv(OUT / "q2_module_permutation_oof.csv", index=False)

    # Reuse the exact OOF/model outputs just saved; the checkpointed 4-worker
    # bootstrap and postprocessor are also the default path for run_all.
    bootstrap_only_from_saved()
    postprocess_from_saved()
    print(f"Q2 complete: {OUT}; full outputs are checkpointed and verified", flush=True)


def refresh_compound_only_from_saved() -> None:
    """Refit only the 150 compound-only outer models for the current dictionary.

    The all-feature and style-adjusted OOF outputs, raw bootstrap fits, shared
    splits, and source arrays are reused exactly as saved.
    """
    started = time.perf_counter()
    required = [
        "q2_feature_importance_all_methods.csv",
        "q2_oof_predictions.csv",
        "q2_target_model_metrics.csv",
        "q2_module_permutation_oof.csv",
        "q2_spearman_all231.csv",
    ]
    absent = [name for name in required if not (OUT / name).is_file()]
    if absent:
        raise FileNotFoundError(
            f"Cannot refresh candidate-only model without saved core results: {absent}"
        )
    bundle = data.load_data()
    X = pd.DataFrame(
        np.asarray(bundle["X_raw"], dtype=float), columns=list(map(str, bundle["feature_names"]))
    )
    Y = pd.DataFrame(
        np.asarray(bundle["y_z"], dtype=float), columns=list(map(str, bundle["target_names"]))
    )
    styles = np.asarray(bundle["styles"]).astype(str)
    feature_dict = _ensure_candidate_eligibility()
    candidates = (
        feature_dict.loc[feature_dict["top3_eligible"].astype(bool), "field_name"]
        .astype(str)
        .tolist()
    )
    if len(candidates) != feature_dict["role"].astype(str).eq("compound").sum():
        raise ValueError(
            "Candidate eligibility must exactly match the frozen official compound role"
        )
    if set(candidates) - set(X.columns):
        raise ValueError("Candidate dictionary contains fields absent from canonical X")

    existing_predictions = pd.read_csv(OUT / "q2_oof_predictions.csv")
    existing_importance = pd.read_csv(OUT / "q2_feature_importance_all_methods.csv")
    existing_scores = pd.read_csv(OUT / "q2_target_model_metrics.csv")
    existing_module = pd.read_csv(OUT / "q2_module_permutation_oof.csv")
    for frame, col, path in (
        (existing_predictions, "tag", "q2_oof_predictions.csv"),
        (existing_importance, "tag", "q2_feature_importance_all_methods.csv"),
        (existing_scores, "tag", "q2_target_model_metrics.csv"),
        (existing_module, "tag", "q2_module_permutation_oof.csv"),
    ):
        if not frame[col].isin({"chemistry", "style_adjusted", "compound_only"}).all():
            raise ValueError(f"Unexpected Q2 model tags in {path}; refusing candidate-only refresh")
    retained_predictions = existing_predictions[existing_predictions.tag.ne("compound_only")]
    retained_importance = existing_importance[existing_importance.tag.ne("compound_only")]
    retained_module = existing_module[existing_module.tag.ne("compound_only")]

    pred_comp, shap_comp, models_comp = _fit_cv(
        X[candidates], Y, styles, candidates, "compound_only"
    )
    rho = pd.read_csv(OUT / "q2_spearman_all231.csv", index_col=0)
    _, _, graph, membership, cutoff = _network(rho)
    graph.graph["cutoff"] = cutoff
    module_comp = _module_permutation(
        models_comp,
        X[candidates],
        Y,
        styles,
        {feature: membership[feature] for feature in candidates},
    )
    predictions = pd.concat([retained_predictions, pred_comp], ignore_index=True)
    importance = pd.concat([retained_importance, shap_comp], ignore_index=True)
    scores = _score_predictions(predictions)
    module_perm = pd.concat([retained_module, module_comp], ignore_index=True)
    predictions.to_csv(OUT / "q2_oof_predictions.csv", index=False)
    scores.to_csv(OUT / "q2_target_model_metrics.csv", index=False)
    importance.to_csv(OUT / "q2_feature_importance_all_methods.csv", index=False)
    module_perm.to_csv(OUT / "q2_module_permutation_oof.csv", index=False)

    modules = pd.read_csv(OUT / "q2_network_modules.csv").set_index("feature")
    metadata = feature_dict.set_index("field_name")
    modules["display_name"] = metadata.loc[modules.index, "display_name"]
    modules["role"] = metadata.loc[modules.index, "role"]
    modules.to_csv(OUT / "q2_network_modules.csv", index_label="feature")

    metadata_path = OUT / "q2_run_metadata.json"
    run_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    role_counts = feature_dict["role"].astype(str).value_counts().to_dict()
    run_metadata.setdefault("data", {}).update(
        {
            "n_role_compound_predictors": len(candidates),
            "n_specific_top3_candidates": len(candidates),
            "noncompound_control_predictors": 231 - len(candidates),
            "role_counts": {str(key): int(value) for key, value in role_counts.items()},
            "candidate_definition": "official feature_dictionary.top3_eligible; role=compound",
            "eligible_candidate_fields": candidates,
            "candidate_audit": "solution/tables/role_eligibility_correction.csv",
        }
    )
    compound_metrics = scores[scores.tag.eq("compound_only")]
    if len(compound_metrics) != 50:
        raise ValueError("Refreshed compound_only scores do not cover all 50 targets")
    run_metadata.setdefault("models", {}).update(
        {
            "outer_fit_count": 450,
            "design": "chemistry and style_adjusted reused; compound_only refreshed 3 folds x 50 targets",
            "variants": [
                "chemistry: all231",
                "style_adjusted: all231 plus style one-hot",
                f"compound_only: {len(candidates)} official eligible specific molecules",
            ],
            "candidate_only_refresh": {
                "new_catboost_fits": 150,
                "retained_full_feature_fits": 300,
                "seconds": time.perf_counter() - started,
                "feature_count": len(candidates),
            },
            "mean_oof_metrics_by_variant": {
                **run_metadata.get("models", {}).get("mean_oof_metrics_by_variant", {}),
                "compound_only": {
                    "R2": float(compound_metrics["R2"].mean()),
                    "RMSE": float(compound_metrics["RMSE"].mean()),
                    "MAE": float(compound_metrics["MAE"].mean()),
                },
            },
        }
    )
    run_metadata.setdefault("bootstrap", {}).update(
        {"candidate_pool_n": len(candidates), "reranked_from_saved_importance": True}
    )
    run_metadata["candidate_refresh_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    metadata_path.write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Q2 compound_only refresh complete: {len(candidates)} candidates x 50 targets x 3 folds; "
        f"{time.perf_counter() - started:.1f}s; other 300 fits and 100x50 bootstrap reused",
        flush=True,
    )


# 从已保存结果汇总化合物重要性和稳定性证据。
def postprocess_from_saved(
    reuse_representative_shap: bool = False, draw_figures: bool = True
) -> None:
    """Finish tables/figures from completed expensive OOF + bootstrap CSVs.

    This mode deliberately does not repeat the main OOF models or the 100×50
    bootstrap. Representative style-adjusted SHAP scatter points can be reused
    when only the candidate eligibility definition changed.
    """
    started = time.perf_counter()
    required = [
        "q2_feature_importance_all_methods.csv",
        "q2_oof_predictions.csv",
        "q2_target_model_metrics.csv",
        "q2_module_permutation_oof.csv",
        "q2_bootstrap_importance_long.csv",
    ]
    absent = [f for f in required if not (OUT / f).exists()]
    if absent:
        raise FileNotFoundError(f"Cannot postprocess; missing completed Q2 results: {absent}")
    bundle = data.load_data()
    X = pd.DataFrame(
        np.asarray(bundle["X_raw"], dtype=float), columns=list(map(str, bundle["feature_names"]))
    )
    Y = pd.DataFrame(
        np.asarray(bundle["y_z"], dtype=float), columns=list(map(str, bundle["target_names"]))
    )
    styles = np.asarray(bundle["styles"]).astype(str)
    _target_dictionary(list(Y.columns)).to_csv(OUT / "q2_target_dictionary.csv", index=False)
    feature_dict = _ensure_candidate_eligibility()
    dict_by_field = feature_dict.set_index("field_name")
    mod_map = pd.read_csv(OUT / "q2_network_modules.csv").set_index("feature")["module"].to_dict()
    candidates = (
        feature_dict.loc[feature_dict["top3_eligible"].astype(bool), "field_name"]
        .astype(str)
        .tolist()
    )
    name_map = dict_by_field["display_name"].to_dict()
    style_dummies = pd.get_dummies(
        pd.Series(styles, name="beer_style"), prefix="style", dtype=float
    )
    Xstyle = pd.concat([X.reset_index(drop=True), style_dummies.reset_index(drop=True)], axis=1)
    folds = _outer_splits(styles)

    importance = pd.read_csv(OUT / "q2_feature_importance_all_methods.csv")
    shap_adj = importance[
        (importance.tag == "style_adjusted") & (importance.method == "heldout_mean_abs_TreeSHAP")
    ].copy()
    predictions = pd.read_csv(OUT / "q2_oof_predictions.csv")
    scores = pd.read_csv(OUT / "q2_target_model_metrics.csv")
    module_perm = pd.read_csv(OUT / "q2_module_permutation_oof.csv")
    beta_sensitivity = pd.read_csv(OUT / "q2_network_parameter_sensitivity.csv")
    bootstrap = pd.read_csv(OUT / "q2_bootstrap_importance_long.csv")
    comp_boot = bootstrap[bootstrap.feature.isin(candidates)].copy()
    # Re-rank within specific-molecule candidates; bulk totals remain controls.
    comp_boot["candidate_rank"] = comp_boot.groupby(["bootstrap", "target"]).importance.rank(
        ascending=False, method="first"
    )
    comp_boot["top3_candidates"] = comp_boot["candidate_rank"] <= 3
    bootstrap["candidate_rank"] = np.nan
    bootstrap["top3_candidates"] = False
    bootstrap["rank_compounds"] = np.nan
    bootstrap["top3_compounds"] = False
    bootstrap.loc[comp_boot.index, "candidate_rank"] = comp_boot["candidate_rank"].to_numpy()
    bootstrap.loc[comp_boot.index, "top3_candidates"] = comp_boot["top3_candidates"].to_numpy()
    bootstrap.loc[comp_boot.index, "rank_compounds"] = comp_boot["candidate_rank"].to_numpy()
    bootstrap.loc[comp_boot.index, "top3_compounds"] = comp_boot["top3_candidates"].to_numpy()
    bootstrap.to_csv(OUT / "q2_bootstrap_importance_long.csv", index=False)
    comp_boot["top3"] = comp_boot["top3_candidates"].astype(bool)
    comp_boot["rank"] = comp_boot["candidate_rank"]
    comp_boot["display_name"] = comp_boot.feature.map(name_map)
    comp_boot["module"] = comp_boot.feature.map(
        pd.read_csv(OUT / "q2_network_modules.csv").set_index("feature")["module"].to_dict()
    )
    boot_summary = comp_boot.groupby(["target", "feature", "display_name"], as_index=False).agg(
        top3_frequency=("top3", "mean"),
        median_rank=("rank", "median"),
        q10_rank=("rank", lambda s: s.quantile(0.1)),
        q90_rank=("rank", lambda s: s.quantile(0.9)),
        mean_importance=("importance", "mean"),
        sd_importance=("importance", "std"),
    )
    boot_summary["module"] = boot_summary.feature.map(
        comp_boot.drop_duplicates("feature").set_index("feature").module
    )
    boot_summary.to_csv(OUT / "q2_bootstrap_top3_compounds.csv", index=False)
    global_boot_summary = boot_summary.groupby(["feature", "display_name"], as_index=False).agg(
        top3_frequency=("top3_frequency", "mean"),
        mean_importance=("mean_importance", "mean"),
        median_rank=("median_rank", "median"),
        q10_rank=("q10_rank", "median"),
        q90_rank=("q90_rank", "median"),
    )
    global_boot_summary["module"] = global_boot_summary.feature.map(mod_map)
    global_boot_summary.sort_values(["top3_frequency", "mean_importance"], ascending=False).to_csv(
        OUT / "q2_top3_global_stability.csv", index=False
    )

    shap_summary = (
        shap_adj[shap_adj.feature.isin(candidates)]
        .groupby(["target", "feature"], as_index=False)
        .importance.mean()
        .rename(columns={"importance": "mean_heldout_abs_shap"})
    )
    shap_summary["display_name"] = shap_summary.feature.map(name_map)
    shap_summary["module"] = shap_summary.feature.map(mod_map)
    shap_summary["shap_rank"] = shap_summary.groupby("target").mean_heldout_abs_shap.rank(
        ascending=False, method="min"
    )
    shap_summary.to_csv(OUT / "q2_oof_compound_shap_by_target.csv", index=False)
    shap_top = (
        shap_summary.sort_values(["target", "mean_heldout_abs_shap"], ascending=[True, False])
        .groupby("target")
        .head(3)
    )
    shap_top.to_csv(OUT / "q2_top3_heldout_compounds.csv", index=False)
    compound_only = (
        importance[(importance.tag == "compound_only") & importance.feature.isin(candidates)]
        .groupby(["target", "feature"], as_index=False)
        .importance.mean()
    )
    compound_only["rank"] = compound_only.groupby("target").importance.rank(
        ascending=False, method="min"
    )
    co_top = compound_only[compound_only["rank"] <= 3]
    sensitivity_rows = []
    for target in Y.columns:
        left = set(shap_top.loc[shap_top.target == target, "feature"])
        right = set(co_top.loc[co_top.target == target, "feature"])
        sensitivity_rows.append(
            {
                "target": target,
                "style_adjusted_top3": ";".join(sorted(left)),
                "compound_only_top3": ";".join(sorted(right)),
                "top3_jaccard": len(left & right) / max(1, len(left | right)),
                "substitute_modules": ";".join(
                    sorted({mod_map.get(f, "NA") for f in left ^ right})
                ),
            }
        )
    all_vs_compound = pd.DataFrame(sensitivity_rows)
    all_vs_compound.to_csv(OUT / "q2_all_vs_compound_only_top3.csv", index=False)

    # Style-adjusted ridge coefficients offer a non-tree directional check.
    ridge_rows = []
    for fold, (tr, te) in enumerate(folds):
        for ti, target in enumerate(Y.columns):
            ridge = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                RidgeCV(alphas=np.logspace(-2, 3, 12), cv=3),
            )
            ridge.fit(Xstyle.iloc[tr], Y.iloc[tr, ti].to_numpy(float))
            coefs = ridge[-1].coef_[: len(X.columns)]
            for feature, coef in zip(X.columns, coefs):
                if feature in candidates:
                    ridge_rows.append(
                        {
                            "fold": fold,
                            "target": target,
                            "feature": feature,
                            "display_name": name_map.get(feature, feature),
                            "coefficient_standardized": float(coef),
                            "alpha": float(ridge[-1].alpha_),
                        }
                    )
    ridge_raw = pd.DataFrame(ridge_rows)
    ridge_summary = (
        ridge_raw.groupby(["target", "feature", "display_name"], as_index=False)
        .agg(
            mean_coefficient=("coefficient_standardized", "mean"),
            median_coefficient=("coefficient_standardized", "median"),
            positive_fold_fraction=("coefficient_standardized", lambda s: float((s > 0).mean())),
            mean_abs_coefficient=("coefficient_standardized", lambda s: float(np.mean(np.abs(s)))),
        )
        .sort_values(["target", "mean_abs_coefficient"], ascending=[True, False])
    )
    ridge_summary["ridge_rank"] = ridge_summary.groupby("target").mean_abs_coefficient.rank(
        ascending=False, method="min"
    )
    ridge_summary["module"] = ridge_summary.feature.map(mod_map)
    ridge_summary.to_csv(OUT / "q2_ridge_direction_by_target.csv", index=False)

    # Within-style demeaning removes style-level location shifts before rank correlation.
    style_arr = pd.Series(styles)
    yres = Y.apply(lambda col: col - col.groupby(style_arr).transform("mean"), axis=0)
    rho_rows = []
    for target in Y.columns:
        yr = yres[target].to_numpy(float)
        for feature in candidates:
            xv = X[feature].to_numpy(float)
            xr = xv - pd.Series(xv).groupby(style_arr).transform("mean").to_numpy(float)
            ok = np.isfinite(xr) & np.isfinite(yr)
            val = spearmanr(xr[ok], yr[ok]).statistic if ok.sum() >= 4 else np.nan
            rho_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "display_name": name_map.get(feature, feature),
                    "within_style_spearman": float(val) if np.isfinite(val) else np.nan,
                    "n_pair": int(ok.sum()),
                    "module": mod_map.get(feature, "NA"),
                }
            )
    rho_style = pd.DataFrame(rho_rows)
    rho_style["abs_rho"] = rho_style.within_style_spearman.abs()
    rho_style["rank"] = rho_style.groupby("target").abs_rho.rank(ascending=False, method="min")
    rho_style.to_csv(OUT / "q2_spearman_style_adjusted.csv", index=False)

    # Candidate sets and pairwise method Jaccard, per target.
    boot_top = (
        boot_summary.sort_values(
            ["target", "top3_frequency", "mean_importance"], ascending=[True, False, False]
        )
        .groupby("target")
        .head(3)
    )
    ridge_top = ridge_summary[ridge_summary.ridge_rank <= 3]
    rho_top = rho_style[rho_style["rank"] <= 3]
    method_sets = {
        "TreeSHAP_style_adjusted": shap_top.groupby("target").feature.apply(set).to_dict(),
        "Bootstrap_ExtraTrees": boot_top.groupby("target").feature.apply(set).to_dict(),
        "Ridge_style_adjusted": ridge_top.groupby("target").feature.apply(set).to_dict(),
        "Spearman_within_style": rho_top.groupby("target").feature.apply(set).to_dict(),
    }
    pairs = []
    for target in Y.columns:
        for i, left in enumerate(method_sets):
            for right in list(method_sets)[i + 1 :]:
                a, b = method_sets[left].get(target, set()), method_sets[right].get(target, set())
                pairs.append(
                    {
                        "target": target,
                        "method_a": left,
                        "method_b": right,
                        "jaccard_top3": len(a & b) / max(1, len(a | b)),
                        "n_shared": len(a & b),
                        "module_of_substitutes": ";".join(
                            sorted({mod_map.get(x, "NA") for x in a ^ b})
                        ),
                    }
                )
    pd.DataFrame(pairs).to_csv(OUT / "q2_cross_method_jaccard_by_target.csv", index=False)

    # Complete 150-row primary table plus source/origin/unit/threshold context.
    all_details = []
    q_by_target = scores[scores.tag == "style_adjusted"].set_index("target")
    for target in Y.columns:
        tg = (
            shap_summary[shap_summary.target == target]
            .sort_values("mean_heldout_abs_shap", ascending=False)
            .head(3)
        )
        for rank, row in enumerate(tg.itertuples(), 1):
            bs = boot_summary[
                (boot_summary.target == target) & (boot_summary.feature == row.feature)
            ]
            meta = dict_by_field.loc[row.feature]
            all_details.append(
                {
                    "target": target,
                    "rank_shap_oof": rank,
                    "feature": row.feature,
                    "compound": row.display_name,
                    "module": row.module,
                    "role": meta.role,
                    "origin": _origin_label(meta.role_evidence, meta.origin),
                    "unit": meta.unit,
                    "source": meta.source,
                    "sensory_threshold": meta.threshold,
                    "threshold_unit": meta.threshold_unit,
                    "candidate_note": (
                        "PSI pressure proxy; not a concentration, so OAV is not applicable"
                        if row.feature == "CO2.PSI."
                        else ""
                    ),
                    "outer_R2_style_adjusted": float(q_by_target.loc[target, "R2"]),
                    "outer_RMSE_style_adjusted": float(q_by_target.loc[target, "RMSE"]),
                    "low_predictability_flag": bool(q_by_target.loc[target, "R2"] <= 0),
                    "mean_abs_shap": row.mean_heldout_abs_shap,
                    "bootstrap_top3_frequency": float(bs.top3_frequency.iloc[0])
                    if len(bs)
                    else 0.0,
                    "bootstrap_median_rank": float(bs.median_rank.iloc[0]) if len(bs) else np.nan,
                }
            )
    pd.DataFrame(all_details).to_csv(OUT / "q2_top3_50x3.csv", index=False)

    # Representative full-feature model SHAP samples are unchanged by candidate
    # eligibility. Reuse them for role-only refreshes to avoid new main-model fits.
    representative_refits = 0
    shap_point_path = OUT / "q2_shap_representative_points.csv"
    if reuse_representative_shap:
        if not shap_point_path.is_file():
            raise FileNotFoundError(
                "Saved representative SHAP points are required for candidate refresh"
            )
        shap_points = pd.read_csv(shap_point_path)
        if not set(shap_points.feature.astype(str)).issubset(set(X.columns)):
            raise ValueError("Saved representative SHAP features do not match canonical X")
        if not set(shap_points.feature.astype(str)).issubset(set(candidates)):
            raise ValueError("Saved representative SHAP examples include an ineligible candidate")
    else:
        style_scores = scores[scores.tag == "style_adjusted"].set_index("target").R2
        rep_targets = style_scores.sort_values(ascending=False).head(3).index.tolist()
        rep_pairs = set()
        for target in rep_targets:
            feature = (
                shap_summary[shap_summary.target == target]
                .sort_values("mean_heldout_abs_shap", ascending=False)
                .iloc[0]
                .feature
            )
            rep_pairs.add((target, feature))
        shap_points = []
        for target, feature in rep_pairs:
            ti = list(Y.columns).index(target)
            fi = list(Xstyle.columns).index(feature)
            for fold, (tr, te) in enumerate(folds):
                model = _cat_model()
                model.fit(Xstyle.iloc[tr], Y.iloc[tr, ti].to_numpy(float), verbose=False)
                if list(model.feature_names_) != list(Xstyle.columns):
                    raise ValueError("Postprocess SHAP model feature_names_ mismatch")
                sv = model.get_feature_importance(
                    Pool(Xstyle.iloc[te], label=Y.iloc[te, ti].to_numpy(float)), type="ShapValues"
                )[:, fi]
                for idx, sval in zip(te, sv):
                    shap_points.append(
                        {
                            "target": target,
                            "feature": feature,
                            "value": float(X.iloc[idx][feature]),
                            "shap": float(sval),
                            "beer_row": int(idx),
                            "fold": fold,
                        }
                    )
        shap_points = pd.DataFrame(shap_points)
        shap_points.to_csv(shap_point_path, index=False)
        representative_refits = len(rep_pairs) * len(folds)

    # Community-level bootstrap alternatives: frequency any member of a module appears in Top-3.
    module_boot = (
        comp_boot.assign(module=comp_boot.feature.map(mod_map))
        .groupby(["target", "bootstrap", "module"], as_index=False)
        .top3.any()
    )
    module_stability = module_boot.groupby(["target", "module"], as_index=False).agg(
        module_top3_frequency=("top3", "mean"), bootstrap_presence=("top3", "sum")
    )
    module_stability.to_csv(OUT / "q2_bootstrap_module_stability.csv", index=False)

    # Recreate the nine figures from saved results; no expensive outer refit here.
    rho_matrix = pd.read_csv(OUT / "q2_spearman_all231.csv", index_col=0)
    adjacency, tom, graph, membership, cutoff = _network(rho_matrix)
    graph.graph["cutoff"] = cutoff
    fold_network, fold_module_matches = _network_fold_preservation(
        X, styles, rho_matrix, membership
    )
    fold_network.to_csv(OUT / "q2_network_fold_preservation.csv", index=False)
    fold_module_matches.to_csv(OUT / "q2_network_fold_module_matches.csv", index=False)
    all_vs_compound = (
        pd.read_csv(OUT / "q2_all_vs_compound_only_top3.csv")
        if (OUT / "q2_all_vs_compound_only_top3.csv").exists()
        else pd.DataFrame()
    )
    if draw_figures:
        _make_figures(
            rho_matrix,
            tom,
            graph,
            membership,
            list(X.columns),
            feature_dict,
            shap_adj,
            boot_summary,
            scores,
            module_perm,
            all_vs_compound,
            bootstrap,
            beta_sensitivity,
            shap_points,
            predictions,
        )

    # Patch run metadata with a truthful completion/postprocess record.
    metadata_path = OUT / "q2_run_metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    global_stability = pd.read_csv(OUT / "q2_top3_global_stability.csv")
    bootstrap_jaccard = pd.read_csv(OUT / "q2_bootstrap_jaccard_by_target.csv")
    candidate_fields = (
        feature_dict.loc[feature_dict["top3_eligible"].astype(bool), "field_name"]
        .astype(str)
        .tolist()
    )
    role_counts = feature_dict["role"].astype(str).value_counts().to_dict()
    metadata.setdefault("data", {}).update(
        {
            "n_role_compound_predictors": len(candidate_fields),
            "n_specific_top3_candidates": len(candidate_fields),
            "noncompound_control_predictors": len(X.columns) - len(candidate_fields),
            "role_counts": {str(key): int(value) for key, value in role_counts.items()},
            "candidate_definition": "official feature_dictionary.top3_eligible; role=compound",
            "candidate_audit": "solution/tables/role_eligibility_correction.csv",
            "eligible_candidate_fields": candidate_fields,
        }
    )
    data_metadata = metadata["data"]
    data_metadata["specific_candidate_exclusion_reasons"] = {
        str(row.field_name): str(row.top3_exclusion_reason)
        for row in feature_dict.loc[
            feature_dict["role"].astype(str).eq("bulk_measurement")
        ].itertuples()
    }
    data_metadata["unit_interpretation_notes"] = {
        "CO2.PSI.": "Named carbon dioxide analyte; PSI is a pressure proxy, not concentration; OAV is not applicable.",
        "betaglucan.mg.L.": str(
            feature_dict.loc[
                feature_dict.field_name.eq("betaglucan.mg.L."), "top3_exclusion_reason"
            ].iloc[0]
        ),
    }
    metadata.setdefault("bootstrap", {}).update(
        {
            "candidate_pool_n": len(candidate_fields),
            "mean_target_top3_pairwise_jaccard": float(
                bootstrap_jaccard["mean_top3_jaccard"].mean()
            ),
            "global_max_candidate_top3_frequency": float(global_stability["top3_frequency"].max()),
            "global_max_candidate": str(
                global_stability.sort_values("top3_frequency", ascending=False).iloc[0][
                    "display_name"
                ]
            ),
        }
    )
    runtime = metadata.setdefault("runtime_components_seconds", {})
    models_metadata = metadata.setdefault("models", {})
    candidate_refresh_seconds = float(
        models_metadata.get("candidate_only_refresh", {}).get("seconds", 0.0)
    )
    postprocess_seconds = float(time.perf_counter() - started)
    runtime["candidate_only_refit"] = candidate_refresh_seconds
    runtime["postprocess_final"] = postprocess_seconds
    metadata["completed_pipeline_wall_seconds"] = float(sum(runtime.values()))
    metadata["runtime_note"] = (
        "Active durations include the original 300 chemistry/style-adjusted outer fits and original "
        "100x50 stratified bootstrap, followed by the corrected 150 compound_only outer fits and saved-result "
        "postprocessing. The 300 unaffected fits and bootstrap were reused during the eligibility correction."
    )
    compound_metrics = scores[scores.tag.eq("compound_only")]
    if len(compound_metrics) == 50:
        models_metadata = metadata.setdefault("models", {})
        variant_metrics = models_metadata.setdefault("mean_oof_metrics_by_variant", {})
        variant_metrics["compound_only"] = {
            "R2": float(compound_metrics["R2"].mean()),
            "RMSE": float(compound_metrics["RMSE"].mean()),
            "MAE": float(compound_metrics["MAE"].mean()),
        }
        models_metadata["outer_fit_count"] = 450
        models_metadata["variants"] = [
            "chemistry: all231",
            "style_adjusted: all231 plus style one-hot",
            f"compound_only: {len(candidate_fields)} official eligible specific molecules",
        ]
    else:
        raise ValueError("Postprocess requires exactly 50 compound_only target metrics")
    metadata["completed_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    metadata.update(
        {
            "postprocessed_from_saved_results": True,
            "postprocess_seconds": time.perf_counter() - started,
            "ridge_method": "per-fold median-impute + standardize + RidgeCV; style one-hot controlled",
            "style_adjusted_spearman": "within-style mean demeaning then Spearman; descriptive sensitivity",
            "representative_shap_refits": representative_refits,
            "representative_shap_points_reused": bool(reuse_representative_shap),
            "input_feature_name_assertions": (
                "reused saved points from unchanged all-feature model"
                if reuse_representative_shap
                else "passed for representative style-adjusted refits"
            ),
            "figures_redrawn_in_postprocess": bool(draw_figures),
        }
    )
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(
        f"Q2 postprocess complete in {time.perf_counter() - started:.1f}s; no full OOF/bootstrap rerun",
        flush=True,
    )


# 复用已有折外结果，单独运行分层重采样。
def bootstrap_only_from_saved() -> None:
    """Resume/run 100 stratified resamples only; OOF CatBoost results are reused.

    Four independent loky workers process fixed replicate IDs. Each ExtraTrees
    fit uses one thread to avoid nested oversubscription. Results and exact beer
    row indices are checkpointed every five replicate IDs.
    """
    if (
        not (OUT / "q2_oof_predictions.csv").exists()
        or not (OUT / "q2_module_permutation_oof.csv").exists()
    ):
        raise FileNotFoundError(
            "Bootstrap-only requires saved OOF predictions and module-permutation results"
        )
    bundle = data.load_data()
    X = pd.DataFrame(
        np.asarray(bundle["X_raw"], dtype=float), columns=list(map(str, bundle["feature_names"]))
    )
    Y = pd.DataFrame(
        np.asarray(bundle["y_z"], dtype=float), columns=list(map(str, bundle["target_names"]))
    )
    styles = np.asarray(bundle["styles"]).astype(str)
    d = _ensure_candidate_eligibility()
    candidates = d.loc[d["top3_eligible"].astype(bool), "field_name"].astype(str).tolist()
    style_dummies = pd.get_dummies(
        pd.Series(styles, name="beer_style"), prefix="style", dtype=float
    )
    Xstyle = pd.concat([X.reset_index(drop=True), style_dummies.reset_index(drop=True)], axis=1)
    names, targets = list(Xstyle.columns), list(Y.columns)
    compound_indices = np.array([names.index(c) for c in candidates], dtype=np.int32)
    style_groups = [np.flatnonzero(styles == s).astype(np.int32) for s in np.unique(styles)]
    result_path = OUT / "q2_bootstrap_importance_long.csv"
    progress_path = OUT / "q2_bootstrap_progress.json"
    index_path = OUT / "q2_bootstrap_indices.npz"
    seed = SEED
    existing = (
        json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    )
    completed = set(map(int, existing.get("completed_replicates", [])))
    if result_path.exists() and not progress_path.exists():
        raise RuntimeError("Found untracked bootstrap CSV; refusing duplicate appends")
    sampled = {}
    if index_path.exists():
        with np.load(index_path, allow_pickle=False) as z:
            sampled = {int(k.replace("rep_", "")): z[k].copy() for k in z.files}
    if result_path.exists():
        saved_reps = set(
            pd.read_csv(result_path, usecols=["bootstrap"]).bootstrap.astype(int).unique()
        )
        completed.update(saved_reps)
    for b in sorted(completed - set(sampled)):
        rng = np.random.default_rng(seed + b)
        sampled[b] = np.concatenate(
            [rng.choice(ix, size=len(ix), replace=True) for ix in style_groups]
        ).astype(np.int32)
    x_values = Xstyle.to_numpy(dtype=float)
    y_values = Y.to_numpy(dtype=float)
    started = time.perf_counter()
    first_write = not result_path.exists()
    pending = [b for b in range(N_BOOT) if b not in completed]
    completed_at_start = len(completed)
    for start_ix in range(0, len(pending), 5):
        reps = pending[start_ix : start_ix + 5]
        tasks = (
            delayed(_bootstrap_one_replicate)(
                b,
                x_values,
                y_values,
                names,
                targets,
                style_groups,
                compound_indices,
                seed,
                BOOT_TREES,
            )
            for b in reps
        )
        results = Parallel(n_jobs=4, backend="loky", batch_size=1)(tasks)
        chunk = pd.concat([r[0] for r in results], ignore_index=True)
        chunk.to_csv(result_path, mode="w" if first_write else "a", header=first_write, index=False)
        first_write = False
        for b, (_, draw) in zip(reps, results):
            sampled[b] = draw
            completed.add(b)
        tmp_index = index_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_index, **{f"rep_{b:03d}": a for b, a in sorted(sampled.items())})
        tmp_index.replace(index_path)
        elapsed = time.perf_counter() - started
        done_new = len(completed) - completed_at_start
        eta = elapsed / max(1, done_new) * max(0, len(pending) - done_new)
        progress = {
            "replicates_total": N_BOOT,
            "completed_replicates": sorted(completed),
            "seed_base": seed,
            "replicate_seed": "seed_base + replicate_id",
            "trees_per_model": BOOT_TREES,
            "targets": len(targets),
            "features": len(names),
            "within_style_sampling": "with replacement; each style sample count preserved",
            "workers": 4,
            "threads_per_model": 1,
            "elapsed_seconds_this_invocation": elapsed,
            "eta_seconds": eta,
        }
        progress_path.write_text(
            json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"Bootstrap checkpoint {len(completed)}/{N_BOOT}; elapsed={elapsed:.1f}s; ETA={eta:.1f}s",
            flush=True,
        )

    # Compact tables are deterministic reductions of the checkpointed long data.
    bootstrap = pd.read_csv(result_path)
    bootstrap = bootstrap[bootstrap.feature.isin(candidates)].copy()
    bootstrap["top3"] = bootstrap.top3_compounds.astype(bool)
    bootstrap["rank"] = pd.to_numeric(bootstrap.rank_compounds, errors="coerce")
    bootstrap["display_name"] = bootstrap.feature.map(
        d.set_index("field_name").display_name.to_dict()
    )
    mod_map = pd.read_csv(OUT / "q2_network_modules.csv").set_index("feature").module.to_dict()
    bootstrap["module"] = bootstrap.feature.map(mod_map)
    summary = bootstrap.groupby(["target", "feature", "display_name"], as_index=False).agg(
        top3_frequency=("top3", "mean"),
        median_rank=("rank", "median"),
        q10_rank=("rank", lambda s: s.quantile(0.1)),
        q90_rank=("rank", lambda s: s.quantile(0.9)),
        mean_importance=("importance", "mean"),
        sd_importance=("importance", "std"),
    )
    summary["module"] = summary.feature.map(mod_map)
    summary.to_csv(OUT / "q2_bootstrap_top3_compounds.csv", index=False)
    (
        summary.groupby(["feature", "display_name"], as_index=False)
        .agg(
            top3_frequency=("top3_frequency", "mean"),
            mean_importance=("mean_importance", "mean"),
            median_rank=("median_rank", "median"),
            q10_rank=("q10_rank", "median"),
            q90_rank=("q90_rank", "median"),
        )
        .assign(module=lambda f: f.feature.map(mod_map))
        .sort_values(["top3_frequency", "mean_importance"], ascending=False)
        .to_csv(OUT / "q2_top3_global_stability.csv", index=False)
    )
    jacc = []
    for target, g in bootstrap.groupby("target"):
        sets = [set(z.loc[z.top3, "feature"]) for _, z in g.groupby("bootstrap")]
        vals = [len(a & b) / max(1, len(a | b)) for i, a in enumerate(sets) for b in sets[i + 1 :]]
        jacc.append(
            {
                "target": target,
                "mean_top3_jaccard": float(np.mean(vals)) if vals else np.nan,
                "median_top3_jaccard": float(np.median(vals)) if vals else np.nan,
                "n_bootstrap": len(sets),
            }
        )
    pd.DataFrame(jacc).to_csv(OUT / "q2_bootstrap_jaccard_by_target.csv", index=False)
    module_boot = bootstrap.groupby(["target", "bootstrap", "module"], as_index=False).top3.any()
    (
        module_boot.groupby(["target", "module"], as_index=False)
        .top3.agg(module_top3_frequency="mean", bootstrap_presence="sum")
        .to_csv(OUT / "q2_bootstrap_module_stability.csv", index=False)
    )
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["status"] = "complete"
    progress["importance_file"] = str(result_path)
    progress["indices_file"] = str(index_path)
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Bootstrap-only complete: {N_BOOT} reps; checkpointed indices; elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )


def redraw_figures_from_saved(draw_network_figures: bool = True) -> None:
    """Redraw selected Q2 figures from saved evidence; never refit models."""
    bundle = data.load_data()
    X = pd.DataFrame(
        np.asarray(bundle["X_raw"], dtype=float), columns=list(map(str, bundle["feature_names"]))
    )
    feature_dict = _ensure_candidate_eligibility()
    rho = pd.read_csv(OUT / "q2_spearman_all231.csv", index_col=0)
    _, tom, graph, membership, cutoff = _network(rho)
    graph.graph["cutoff"] = cutoff
    importance = pd.read_csv(OUT / "q2_feature_importance_all_methods.csv")
    shap_adj = importance[
        (importance.tag == "style_adjusted") & (importance.method == "heldout_mean_abs_TreeSHAP")
    ]
    boot_summary = pd.read_csv(OUT / "q2_bootstrap_top3_compounds.csv")
    scores = pd.read_csv(OUT / "q2_target_model_metrics.csv")
    module_perm = pd.read_csv(OUT / "q2_module_permutation_oof.csv")
    all_vs_compound = pd.read_csv(OUT / "q2_all_vs_compound_only_top3.csv")
    bootstrap = pd.read_csv(OUT / "q2_bootstrap_importance_long.csv")
    beta_sensitivity = pd.read_csv(OUT / "q2_network_parameter_sensitivity.csv")
    shap_rows = pd.read_csv(OUT / "q2_shap_representative_points.csv")
    predictions = pd.read_csv(OUT / "q2_oof_predictions.csv")
    _make_figures(
        rho,
        tom,
        graph,
        membership,
        list(X.columns),
        feature_dict,
        shap_adj,
        boot_summary,
        scores,
        module_perm,
        all_vs_compound,
        bootstrap,
        beta_sensitivity,
        shap_rows,
        predictions,
        draw_network_figures=draw_network_figures,
    )
    selection = "figures 14-22" if draw_network_figures else "figures 16-22 (14/15 preserved)"
    print(f"Q2 {selection} redrawn from saved evidence; no model refits", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--postprocess", action="store_true", help="finish from saved outer/bootstrap CSVs"
    )
    parser.add_argument(
        "--bootstrap-only",
        action="store_true",
        help="run only stratified bootstrap from saved OOF results",
    )
    parser.add_argument(
        "--refresh-eligibility",
        action="store_true",
        help="refit only compound_only OOF models and rebuild candidate outputs from saved results",
    )
    parser.add_argument(
        "--postprocess-tables-only",
        action="store_true",
        help="rebuild Q2 tables and metadata without writing figures",
    )
    parser.add_argument(
        "--redraw-figures", action="store_true", help="redraw figures from saved Q2 evidence"
    )
    parser.add_argument(
        "--plots-only", action="store_true", help="redraw figures 16-22 and preserve figures 14/15"
    )
    args = parser.parse_args()
    if args.bootstrap_only:
        bootstrap_only_from_saved()
    elif args.refresh_eligibility:
        refresh_compound_only_from_saved()
        postprocess_from_saved(reuse_representative_shap=True)
    elif args.postprocess_tables_only:
        postprocess_from_saved(reuse_representative_shap=True, draw_figures=False)
    elif args.postprocess:
        postprocess_from_saved()
    elif args.redraw_figures:
        redraw_figures_from_saved()
    elif args.plots_only:
        redraw_figures_from_saved(draw_network_figures=False)
    else:
        run()
