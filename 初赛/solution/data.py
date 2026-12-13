
"""Shared, provenance-preserving data contract for the beer challenge.

Run from the project root with ``.venv/Scripts/python.exe solution/data.py``.
Source attachments and the author-released sensory file are read-only.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
TABLES = Path(__file__).resolve().parent / "tables"
FIGURES = Path(__file__).resolve().parent / "figures"
REFERENCE_METADATA = Path(__file__).resolve().parent / "reference_metadata"
_LEGACY_PREP = ROOT / "analysis" / "preparation"
PREP = (
    REFERENCE_METADATA
    if (REFERENCE_METADATA / "raw_sensory_v4_audit.json").exists()
    else _LEGACY_PREP
)
AUDIT_DIR = (
    REFERENCE_METADATA
    if all(
        (REFERENCE_METADATA / n).exists()
        for n in ("a_transform_checks.csv", "a_chemical_name_map.csv")
    )
    else PREP / "tables"
)
SEED = 20261027
REPEAT_SEEDS = (20261027, 20261028, 20261029, 20261030, 20261031)
Z_TOLERANCE = 1e-7
ALIASES = {"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity"}
META = ["beer", "beer_id", "tasting_category_fine"]
DERIVED = {"esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum", "kcalperc"}
# Roles are determined from the official dictionary's analyte identity, not
# inferred from its display unit. In particular, A.U. still names compounds,
# v/v is ethanol content, and PSI is a pressure proxy for the named molecule
# CO2. The latter remains a network candidate but is not a concentration for
# odor-activity-value calculations.
PHYSICAL_MEASURE_FIELDS = {
    "color.EBC.": "Color is an EBC color measurement, not a single molecule",
    "pH": "pH is a physicochemical acidity measure, not a single molecule",
    "bitterness": "Official dictionary identifies iso-alpha acids as an IBU bitterness measure; it is an aggregate acid family/index, not one named molecule",
}
BULK_MEASUREMENT_FIELDS = {
    "protein.g.L.": "Official dictionary identifies bulk total protein; not a single molecule",
    "GFS": "Official dictionary identifies sugars as an aggregate sugar measurement; not a single molecule",
    "unfermentables": "Official dictionary identifies the aggregate unfermentable fraction; not a single molecule",
    "iron": "Official dictionary identifies elemental iron; it is an elemental measurement, not a specific molecular flavor compound",
    "betaglucan.mg.L.": "Official dictionary identifies generic Betaglucan (Malt, mg/L) without linkage/CAS; NCBI PubChem yeast beta-D-glucan record (https://pubchem.ncbi.nlm.nih.gov/compound/YEAST-beta-D-GLUCAN) says it may not be a discrete structure; conservatively treat the generic analyte as a polysaccharide-family measurement, not one flavor molecule",
}
UNIT_INTERPRETATION_NOTES = {
    "CO2.PSI.": "Named analyte is carbon dioxide; PSI is a pressure proxy, not concentration, so do not calculate OAV from this field",
}


def _attachment_dir() -> Path:
    configured = os.environ.get("MATHORCUP_DATA_DIR")
    if configured:
        folder = Path(configured).expanduser().resolve()
        required = [f"{i}.csv" for i in (1, 2, 4, 5, 6, 7)] + ["3.xlsx", "8.xlsx"]
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"MATHORCUP_DATA_DIR lacks required attachment files: {missing} ({folder})"
            )
        return folder
    candidates = list(ROOT.glob("2026*/*赛道A初赛/附件"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one official attachment folder, found {len(candidates)}")
    return candidates[0]


def _raw_sensory_path() -> Path:
    configured = os.environ.get("MATHORCUP_RAW_SENSORY")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MATHORCUP_RAW_SENSORY does not exist: {path}")
        return path
    return ROOT / "references" / "zenodo_v4_2026-10-24" / "Raw sensory data anonymized.csv"


def _norm(value) -> str:
    s = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return re.sub(r"[^\w]+", "", s, flags=re.UNICODE)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_data() -> dict[str, np.ndarray]:
    """Load the canonical arrays; rows are in official attachment 4.csv order."""
    path = ARTIFACTS / "data_bundle.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Data bundle is absent; run .venv/Scripts/python.exe solution/data.py ({path})"
        )
    with np.load(path, allow_pickle=False) as bundle:
        return {key: bundle[key] for key in bundle.files}


# 以多目标评分指纹关联匿名原始记录与官方样本。
def _raw_z_and_mapping(raw: pd.DataFrame, official: pd.DataFrame, targets: list[str]):
    """Reconcile raw anonymized ratings to official rows via unique 38-target fingerprints."""
    z = raw.groupby("taster", sort=False)[targets].transform(
        lambda col: (col - col.mean()) / col.std(ddof=1)
    )
    grouped_z = z.assign(beer_name=raw["beer_name"]).groupby("beer_name", sort=True)[targets].mean()
    grouped_raw = (
        raw[targets]
        .assign(beer_name=raw["beer_name"])
        .groupby("beer_name", sort=True)[targets]
        .mean()
    )
    counts = (
        raw.assign(beer_name=raw["beer_name"])
        .groupby("beer_name", sort=True)[targets]
        .agg(lambda col: np.bincount(col.astype(int), minlength=7))
    )
    if grouped_z.index.tolist() != list(range(1, len(official) + 1)):
        raise ValueError(
            "Unexpected anonymized beer_name values; cannot establish empirical mapping"
        )

    audit_path = PREP / "raw_sensory_v4_audit.json"
    prior = json.loads(audit_path.read_text(encoding="utf-8"))
    reproduced = [r["target"] for r in prior["target_details"] if r["reproduced_within_tolerance"]]
    if len(reproduced) != 38 or any(c not in targets for c in reproduced):
        raise ValueError(
            f"Expected 38 previously reconciled target dimensions; found {len(reproduced)}"
        )
    left = grouped_z[reproduced].to_numpy(float)
    right = official[reproduced].to_numpy(float)
    distance = np.max(np.abs(left[:, None, :] - right[None, :, :]), axis=2)
    matches = distance < Z_TOLERANCE
    nmatch = matches.sum(axis=1)
    if not np.all(nmatch == 1) or not np.all(matches.sum(axis=0) == 1):
        raise ValueError("38-dimensional fingerprint does not yield a one-to-one beer mapping")
    official_row = matches.argmax(axis=1)

    # Reorder all three raw-rating summaries into official attachment row order.
    raw_mean = np.empty((len(official), len(targets)), dtype=float)
    z_mean = np.empty_like(raw_mean)
    grade_counts = np.zeros((len(official), len(targets), 7), dtype=np.int32)
    for source_row, dest_row in enumerate(official_row):
        raw_mean[dest_row] = grouped_raw.iloc[source_row].to_numpy(float)
        z_mean[dest_row] = grouped_z.iloc[source_row].to_numpy(float)
        grade_counts[dest_row] = np.stack(counts.iloc[source_row].to_list(), axis=0)

    mapping = pd.DataFrame(
        {
            "anonymous_beer_name": grouped_z.index.astype(int),
            "official_attachment_row_1based": official_row + 1,
            "official_beer": official.iloc[official_row]["beer"].to_numpy(int),
            "matched_fingerprint_dimensions": len(reproduced),
            "unique_match_count": nmatch.astype(int),
            "max_abs_error_on_fingerprint": distance[np.arange(len(distance)), official_row],
            "mapping_authority": "empirical unique match on 38 reconciled raw-z dimensions; no supplied ID crosswalk",
        }
    )
    return raw_mean, z_mean, grade_counts, mapping, reproduced


# 整理特征角色与阈值来源，供后续候选筛选使用。
def _feature_dictionary(feature_names: list[str], attachment: Path) -> pd.DataFrame:
    threshold = pd.read_excel(attachment / "8.xlsx", sheet_name="Sensory thresholds")
    transform = pd.read_csv(AUDIT_DIR / "a_transform_checks.csv")
    name_map = pd.read_csv(AUDIT_DIR / "a_chemical_name_map.csv")
    display_by_field = dict(zip(name_map["field_name"], name_map["display_name"]))

    # Resolve dictionary rows by direct normalized source field names, then by the
    # already audited display-name map. Ambiguous matches remain unknown.
    candidates: dict[str, list[int]] = {}
    for ix, row in threshold.iterrows():
        for key in (row.get("field_name_python"), row.get("field_name_R")):
            if pd.notna(key):
                candidates.setdefault(_norm(key), []).append(ix)
    chemical_name_ix: dict[str, list[int]] = {}
    for ix, row in threshold.iterrows():
        if pd.notna(row.get("chemical_name")):
            chemical_name_ix.setdefault(_norm(row["chemical_name"]), []).append(ix)

    transformed = transform.set_index("field").to_dict("index")
    records = []
    for field in feature_names:
        hits = list(dict.fromkeys(candidates.get(_norm(field), [])))
        display = display_by_field.get(field, "")
        if len(hits) != 1 and display:
            hits = list(dict.fromkeys(chemical_name_ix.get(_norm(display), [])))
        row = threshold.iloc[hits[0]] if len(hits) == 1 else None
        tr = transformed.get(field)
        unit = (
            str(row["unit"]).strip() if row is not None and pd.notna(row.get("unit")) else "unknown"
        )
        origin = (
            str(row["origin_paper"]).strip()
            if row is not None and pd.notna(row.get("origin_paper"))
            else ""
        )
        chem_name = (
            str(row["chemical_name"]).strip()
            if row is not None and pd.notna(row.get("chemical_name"))
            else ""
        )
        if field in DERIVED:
            role = "derived"
            role_evidence = "explicit aggregate field name in official attachment 1.csv"
        elif origin.casefold() == "internal standard solution":
            role = "internal_standard"
            role_evidence = f"official attachment 8.xlsx origin_paper={origin}"
        elif field in PHYSICAL_MEASURE_FIELDS:
            role = "physical"
            role_evidence = PHYSICAL_MEASURE_FIELDS[field]
        elif field in BULK_MEASUREMENT_FIELDS:
            role = "bulk_measurement"
            role_evidence = BULK_MEASUREMENT_FIELDS[field]
        elif row is not None and chem_name:
            role = "compound"
            role_evidence = f"official attachment 8.xlsx chemical_name={chem_name}; explicit analyte identity, independent of reported unit"
        else:
            role = "unknown"
            role_evidence = "not established from source metadata"
        if field in UNIT_INTERPRETATION_NOTES:
            role_evidence += "; " + UNIT_INTERPRETATION_NOTES[field]

        verified = tr["best_transform"] if tr else "not_compared_in_audit"
        transform_text = {
            "log10_positive": "verified log10(raw field value) against calibrated 8.xlsx values; zero remains source-coded",
            "identity": "verified identity against calibrated 8.xlsx values",
            "not_verified": "compared in audit; candidate transforms not verified",
            "not_compared_in_audit": "not covered by calibrated-column transform audit",
        }.get(verified, str(verified))
        thresh = row.get("threshold_median") if row is not None else np.nan
        mean_thresh = row.get("threshold_mean") if row is not None else np.nan
        threshold_unit = unit if pd.notna(thresh) or pd.notna(mean_thresh) else "unknown"
        records.append(
            {
                "field_name": field,
                "display_name": display or chem_name or field,
                "source": "official attachment 1.csv; metadata from official attachment 8.xlsx and preparation audit",
                "role": role,
                "origin": origin or "unknown",
                "unit": unit,
                "transform": transform_text,
                "threshold": thresh,
                "threshold_unit": threshold_unit,
                "threshold_mean": mean_thresh,
                "threshold_type": "sensory defect threshold from 8.xlsx; not an analytical LOD"
                if pd.notna(thresh) or pd.notna(mean_thresh)
                else "unknown",
                "zero_floor_inferred": tr.get("inferred_zero_floor", np.nan) if tr else np.nan,
                "zero_floor_unit": unit
                if tr and pd.notna(tr.get("inferred_zero_floor")) and unit != "unknown"
                else "unknown",
                "role_evidence": role_evidence,
                "metadata_match_count": len(hits),
                "top3_eligible": bool(role == "compound"),
                "top3_exclusion_reason": "" if role == "compound" else role_evidence,
            }
        )
    return pd.DataFrame(records)


def _template_mapping(attachment: Path) -> dict:
    """Inspect template cells/formulas only; never save the source workbook."""
    from openpyxl import load_workbook

    path = attachment / "3.xlsx"
    formulas = load_workbook(path, read_only=True, data_only=False)
    values = load_workbook(path, read_only=True, data_only=True)
    summary = formulas["summary"]
    cached = values["summary"]
    cards = [f"beer_{i}" for i in range(1, 13)]
    official = pd.read_csv(attachment / "4.csv")
    official_targets = set(official.columns[len(META) :])
    aliases = {
        "A_ester_fruity": "A_esters_fruity",
        "F_ester_fruity": "F_esters_fruity",
        "4vg": "X4vg",
    }
    sensory_names = []
    for col in range(2, summary.max_column + 1):
        name = summary.cell(1, col).value
        if not name:
            continue
        summary_formula = summary.cell(2, col).value
        match = re.fullmatch(r"=([^!]+)!\$?([A-Z]+)\$?(\d+)", str(summary_formula))
        if not match:
            continue
        sheet = match.group(1)
        output_cell = f"{match.group(2)}{match.group(3)}"
        source_output_cell = output_cell
        # The official template's AX/Barnyard summary formula points to AG76,
        # which is the separate stale_hops selector. The visible label is at
        # R89 and its selector/formula is AG90 on every beer card. Preserve
        # the source error as evidence, but export the corrected mapping.
        barnyard_correction = None
        if str(name).strip().casefold() == "barnyard":
            barnyard_correction = {
                "source_wrong_summary_formula_example": summary_formula,
                "source_wrong_card_output_cell": "AG76",
                "source_wrong_card_label": formulas[sheet]["R75"].value,
                "corrected_card_label_cell": "R89",
                "corrected_card_label": formulas[sheet]["R89"].value,
                "corrected_card_output_cell": "AG90",
                "corrected_summary_formula_example": f"={sheet}!$AG$90",
                "summary_repair_strategy": "For this mapping only, correct the summary link from AG76 (stale_hops) to AG90 (labelled Barnyard/horsey); do not modify the source workbook.",
            }
            output_cell = "AG90"
        card_formula = formulas[sheet][output_cell].value
        refs = re.findall(r"ISBLANK\(\$?([A-Z]+\$?\d+)\)", str(card_formula), flags=re.I)
        refs = [r.replace("$", "") for r in refs]
        side = "aroma" if output_cell.startswith("Q") else "flavour"
        is_selector = len(refs) >= 2
        selector_cells = sorted(refs, key=lambda c: int(re.search(r"\d+", c).group()))
        selector_cells = sorted(selector_cells, key=lambda c: formulas[sheet][c].column)
        parent_match = (
            re.search(r",\$?([A-Z]+\$?\d+)\)$", str(card_formula)) if not is_selector else None
        )
        parent_cell = parent_match.group(1).replace("$", "") if parent_match else None
        present_cell = refs[0] if not is_selector and refs else None
        source_target = aliases.get(str(name), str(name))
        item = {
            "template_field": str(name),
            "template_summary_column": summary.cell(1, col).column_letter,
            "template_summary_formula_example": summary_formula,
            "card_side": side,
            "card_output_cell": output_cell,
            "card_output_formula": card_formula,
            "official_attachment4_target": source_target
            if source_target in official_targets
            else None,
            "field_status": "template-only; not a measured expert target"
            if name == "comments"
            else "expert sensory target",
        }
        if barnyard_correction is not None:
            item["mapping_correction"] = barnyard_correction
        if is_selector:
            item.update(
                {
                    "input_type": "group intensity selector",
                    "selector_cells_for_scores_1_to_6": selector_cells,
                    "zero_rule": "0 is the formula default when all six selector cells are blank; the 0 marker cell itself is not read by the formula",
                }
            )
        elif parent_cell:
            parent_formula = formulas[sheet][parent_cell].value
            parent_refs = re.findall(
                r"ISBLANK\(\$?([A-Z]+\$?\d+)\)", str(parent_formula), flags=re.I
            )
            parent_refs = [r.replace("$", "") for r in parent_refs]
            parent_refs = sorted(parent_refs, key=lambda c: formulas[sheet][c].column)
            item.update(
                {
                    "input_type": "attribute presence; output inherits group intensity",
                    "presence_input_cell": present_cell,
                    "parent_group_score_cell": parent_cell,
                    "parent_group_selector_cells_for_scores_1_to_6": parent_refs,
                }
            )
        else:
            item["input_type"] = "template-specific formula; inspect source cells"
        if name == "comments":
            item["free_text_area"] = "S93:AF93"
            item["summary_note"] = (
                "summary AZ column links to the merged free-text cell S93:AF93; AG94 is a separate 0-6 selector formula not linked into summary and is not one of the 50 modeled ratings"
            )
            item["non_model_reason"] = "free-text comment, not a numeric expert sensory target"
        for card in cards:
            cell = formulas[card][output_cell]
            item.setdefault("card_formula_cells", {})[card] = f"{card}!{output_cell}"
        sensory_names.append(item)

    formula_count = sum(
        1
        for sheet in formulas
        for row in sheet.iter_rows()
        for cell in row
        if cell.data_type == "f"
    )
    summary_formula_count = sum(
        1 for row in summary.iter_rows() for cell in row if cell.data_type == "f"
    )
    cached_summary_scores_nonzero = sum(
        cached.cell(row, col).value not in (None, 0)
        for row in range(2, cached.max_row + 1)
        for col in range(2, cached.max_column + 1)
    )
    mapping = {
        "unlinked_unmeasured_card_outputs": [
            {"label": "Acetaldehyde aroma", "output_cell": "Q45", "export_value": "无标签"},
            {"label": "Acetaldehyde flavour", "output_cell": "AG45", "export_value": "无标签"},
            {"label": "Unlinked comments selector", "output_cell": "AG94", "export_value": None},
        ],
        "source_workbook": "official attachment 3.xlsx (read only)",
        "sheets": formulas.sheetnames,
        "card_sheets": cards,
        "card_metadata_cells": {
            "date_label": "B1",
            "date_blank_entry_area": "C1:Q1",
            "name_label": "B3",
            "name_blank_entry_area": "C3:Q3",
            "beer_number_label": "R3",
            "beer_number_prefilled": "S3 (1 through 12)",
        },
        "entry_areas_caveat": "The template has no merged-range or validation-defined single-cell anchor for date/name; ranges identify styled blank cells after their labels, and no source workbook change was made.",
        "scale_layout": {
            "aroma": {
                "grade_input_cells_by_group_row": "E,G,I,K,M,O at the group row represent scores 1..6; all blank computes 0",
                "label_row_offset": 1,
                "zero_label_column": "C",
            },
            "flavour": {
                "grade_input_cells_by_group_row": "U,W,Y,AA,AC,AE at the group row represent scores 1..6; all blank computes 0",
                "label_row_offset": 1,
                "zero_label_column": "S",
            },
            "attribute_presence_columns": {"aroma": "C", "flavour": "S"},
        },
        "summary": {
            "header_row": 1,
            "beer_number_column": "A",
            "data_rows": "2:13",
            "field_count_excluding_beer": 51,
            "formula_count": summary_formula_count,
            "workbook_formula_count": formula_count,
            "cached_nonzero_scores": int(cached_summary_scores_nonzero),
            "interpretation": "blank template; summary formulas are present but cached scores are zero",
        },
        "fields": sensory_names,
    }
    formulas.close()
    values.close()
    return mapping


# 分别检查未定义标准化值的处理策略，不将推测当作真值。
def _raw_z_policy_checks(
    raw: pd.DataFrame, official: pd.DataFrame, targets: list[str], mapping: pd.DataFrame
) -> pd.DataFrame:
    """Bounded check of plausible undefined z-score policies; no policy is imputed as truth."""
    values = raw[targets]
    groups = raw.groupby("taster", sort=False)[targets]
    mean = groups.transform("mean")
    sd1 = groups.transform(lambda c: c.std(ddof=1))
    sd0 = groups.transform(lambda c: c.std(ddof=0))
    z1 = (values - mean) / sd1
    z0 = (values - mean) / sd0
    beer = raw["beer_name"].to_numpy()
    official_row = mapping.set_index("anonymous_beer_name")[
        "official_attachment_row_1based"
    ].to_dict()

    def align(frame):
        grouped = frame.assign(_beer=beer).groupby("_beer", sort=True)[targets].mean()
        aligned = np.full((len(official), len(targets)), np.nan)
        for i, anon in enumerate(grouped.index):
            aligned[int(official_row[int(anon)]) - 1] = grouped.iloc[i].to_numpy(float)
        return aligned

    skip1 = align(z1)
    zero1 = align(z1.fillna(0.0))
    skip0 = align(z0)
    truth = official[targets].to_numpy(float)
    prior = json.loads((PREP / "raw_sensory_v4_audit.json").read_text(encoding="utf-8"))
    zero_var = {r["target"]: r["zero_variance_tasters"] for r in prior["target_details"]}
    rows = []
    for j, target in enumerate(targets):
        for policy, pred in (
            ("ddof1_skip_undefined", skip1),
            ("ddof1_set_undefined_to_zero", zero1),
            ("ddof0_skip_undefined", skip0),
        ):
            error = np.abs(pred[:, j] - truth[:, j])
            rows.append(
                {
                    "target": target,
                    "policy": policy,
                    "max_abs_error_vs_attachment4": float(np.nanmax(error)),
                    "mae_vs_attachment4": float(np.nanmean(error)),
                    "cells_changed_vs_ddof1_skip": int(
                        np.sum(np.abs(pred[:, j] - skip1[:, j]) > 1e-12)
                    ),
                    "zero_variance_tasters": int(zero_var.get(target, 0)),
                    "status": "diagnostic only; no alternate policy selected as truth",
                }
            )
    return pd.DataFrame(rows)


def _plots(
    x: pd.DataFrame,
    y: pd.DataFrame,
    styles: np.ndarray,
    raw: pd.DataFrame,
    targets: list[str],
    transform: pd.DataFrame,
    reconciliation: pd.DataFrame,
    raw_mean: np.ndarray,
    reconstructed_z: np.ndarray,
    y_z: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import PALETTE, savefig, set_style

    set_style()
    palette = PALETTE

    def save(fig, name):
        savefig(fig, name)

    # fig01: cohort/style grain and widths of the joined task.
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    counts = pd.Series(styles).value_counts().sort_values()
    ax[0].barh(counts.index, counts.values, color=palette["blue"])
    ax[0].set_xlabel("Independent beers")
    ax[0].set_title("Sample size by official fine style")
    ax[1].bar(
        ["Chemistry\nfeatures", "Sensory\ntargets"],
        [x.shape[1], y.shape[1]],
        color=[palette["teal"], palette["gold"]],
        width=0.62,
    )
    ax[1].set_ylabel("Fields")
    ax[1].set_title("250-beer modeling table")
    for bar in ax[1].patches:
        ax[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            str(int(bar.get_height())),
            ha="center",
        )
    fig.suptitle("Data structure and observed sample scale", fontsize=15)
    save(fig, "fig01_data_structure")

    # fig02: evidence from the existing calibrated-transform audit, not a new fit.
    tr = transform.copy()
    log_ok = tr[tr.best_transform.eq("log10_positive")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].scatter(
        np.arange(len(log_ok)),
        np.maximum(log_ok["log10_positive"], 1e-16),
        s=20,
        color=palette["blue"],
    )
    ax[0].set_yscale("log")
    ax[0].set_xticks(np.arange(0, len(log_ok), 5))
    ax[0].set_xlabel("Verified field index (source order in log10_lod_audit.csv)")
    ax[0].set_ylabel("Maximum absolute log10 reconstruction error")
    ax[0].set_title(f"{len(log_ok)} verified log10 fields")
    floor = log_ok.dropna(subset=["floor_over_minpositive"])
    ax[1].hist(
        floor["floor_over_minpositive"],
        bins=np.linspace(0, 1.05, 15),
        color=palette["teal"],
        edgecolor="white",
    )
    ax[1].set_xlabel("Inferred zero floor / minimum positive concentration")
    ax[1].set_ylabel("Fields")
    ax[1].set_title("Zero-coded values are censoring evidence")
    fig.suptitle("Log-scale reconciliation and inferred detection floors", fontsize=14)
    save(fig, "fig02_log10_lod")

    # fig03: missingness vs each field's observed median; units differ, so this is descriptive only.
    miss = pd.DataFrame(
        {
            "field": x.columns,
            "missing_rate": x.isna().mean().to_numpy(),
            "median_observed": x.median(numeric_only=True).reindex(x.columns).to_numpy(),
        }
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    pts = ax.scatter(
        miss["median_observed"],
        miss["missing_rate"],
        c=miss["missing_rate"],
        cmap="viridis",
        s=30,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_xlabel("Per-field median among observed values (native field scales)")
    ax.set_ylabel("Missing fraction across 250 beers")
    ax.set_title("Exploratory missingness and observed concentration profile")
    ax.text(
        0.02,
        0.98,
        "Descriptive association only; feature units/scales differ; no MNAR claim",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    fig.colorbar(pts, ax=ax, label="Missing fraction")
    save(fig, "fig03_missingness_concentration")

    # fig04: raw grade frequencies and within-beer panel dispersion.
    vals = raw[targets].to_numpy(int)
    freq = np.bincount(vals.ravel(), minlength=7)
    grouped = raw.assign(_beer=raw["beer_name"].to_numpy())
    long = grouped.melt(
        id_vars=["_beer", "taster"], value_vars=targets, var_name="target", value_name="grade"
    )
    per_taster = long.groupby(["_beer", "target", "taster"], as_index=False)["grade"].mean()
    dispersions = per_taster.groupby(["_beer", "target"])["grade"].std(ddof=1).dropna()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5))
    ax[0].bar(np.arange(7), freq / freq.sum(), color=palette["blue"])
    ax[0].set_xticks(np.arange(7))
    ax[0].set_xlabel("Original panel grade (0–6)")
    ax[0].set_ylabel("Share of individual ratings")
    ax[0].set_title("Raw rating distribution")
    ax[1].hist(dispersions, bins=25, color=palette["gold"], edgecolor="white")
    ax[1].set_xlabel("Within-beer, within-attribute SD across tasters")
    ax[1].set_ylabel("Beer–attribute pairs")
    ax[1].set_title("Panel disagreement")
    fig.suptitle("Observed sensory grades and panel heterogeneity", fontsize=14)
    save(fig, "fig04_raw_grades_panel_heterogeneity")

    # fig05: reproduce the supplied z-scale values in the 38 verified dimensions.
    exact = reconciliation[reconciliation["reproduced_within_tolerance"]]
    indices = [targets.index(t) for t in exact["target"]]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6))
    observed = y_z[:, indices].ravel()
    reconstructed = reconstructed_z[:, indices].ravel()
    ax[0].scatter(
        observed, reconstructed, s=9, alpha=0.35, color=palette["blue"], edgecolors="none"
    )
    lo, hi = np.nanmin(observed), np.nanmax(observed)
    ax[0].plot([lo, hi], [lo, hi], color=palette["red"], lw=1, ls="--")
    ax[0].set_xlabel("Official 4.csv standardized value")
    ax[0].set_ylabel("Reconstructed mean of per-taster z-scores")
    ax[0].set_title("250 beers × 38 verified attributes")
    residual = exact["max_abs_error"].to_numpy(float)
    ax[1].bar(np.arange(len(residual)), np.maximum(residual, 1e-16), color=palette["teal"])
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Reconciled target dimension")
    ax[1].set_ylabel("Maximum absolute residual")
    ax[1].set_title("38 unique fingerprint dimensions")
    fig.suptitle("Raw-rating z-score reconciliation (12 dimensions remain unresolved)", fontsize=13)
    save(fig, "fig05_raw_z_reconciliation")


# 按官方样本顺序汇总特征、标签与划分所需数据。
def build() -> dict[str, np.ndarray]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    attachment = _attachment_dir()
    chem = pd.read_csv(attachment / "1.csv", dtype={"beer_id": str})
    official = pd.read_csv(attachment / "4.csv", dtype={"beer_id": str})
    raw_path = _raw_sensory_path()
    raw = pd.read_csv(raw_path, encoding="cp1252").rename(columns=ALIASES)
    targets = official.columns[len(META) :].tolist()
    feature_names = [c for c in chem.columns if c not in META]
    if len(chem) != 250 or len(feature_names) != 231 or len(targets) != 50:
        raise ValueError(f"Unexpected task shape: chemistry={chem.shape}, targets={len(targets)}")
    if chem["beer"].duplicated().any() or official["beer"].duplicated().any():
        raise ValueError("Official beer key is not unique")
    if chem["beer"].tolist() != official["beer"].tolist():
        raise ValueError("Attachments 1.csv and 4.csv row orders differ; explicit join required")

    X = chem[feature_names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    y_z = official[targets].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    raw_mean, reconstructed_z, grade_counts, mapping, reproduced = _raw_z_and_mapping(
        raw, official, targets
    )
    y_grade = np.floor(raw_mean + 0.5).clip(0, 6).astype(np.int8)
    if not np.isfinite(raw_mean).all() or not np.isfinite(y_z).all():
        raise ValueError("Unexpected missing sensory target values")
    styles = chem["tasting_category_fine"].astype(str).to_numpy()
    beers = chem["beer"].to_numpy(dtype=np.int64)

    np.savez_compressed(
        ARTIFACTS / "data_bundle.npz",
        X_raw=X,
        y_z=y_z,
        y_raw=raw_mean,
        y_grade=y_grade,
        grade_counts=grade_counts,
        beers=beers,
        styles=np.asarray(styles, dtype=str),
        feature_names=np.asarray(feature_names, dtype=str),
        target_names=np.asarray(targets, dtype=str),
    )

    split_data: dict[str, np.ndarray] = {"split_seeds": np.asarray(REPEAT_SEEDS, dtype=np.int64)}
    for repeat_i, seed in enumerate(REPEAT_SEEDS):
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for fold_i, (train, test) in enumerate(splitter.split(X, styles)):
            prefix = "" if repeat_i == 0 else f"seed_{seed}_"
            split_data[f"{prefix}train_{fold_i}"] = train.astype(np.int32)
            split_data[f"{prefix}test_{fold_i}"] = test.astype(np.int32)
    np.savez_compressed(ARTIFACTS / "splits.npz", **split_data)

    _write_csv(_feature_dictionary(feature_names, attachment), TABLES / "feature_dictionary.csv")
    _write_csv(mapping, TABLES / "raw_beer_mapping.csv")
    _write_csv(
        _raw_z_policy_checks(raw, official, targets, mapping), TABLES / "raw_z_policy_checks.csv"
    )
    (TABLES / "template_map.json").write_text(
        json.dumps(_template_mapping(attachment), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    trans = pd.read_csv(AUDIT_DIR / "a_transform_checks.csv")
    prior_audit = json.loads((PREP / "raw_sensory_v4_audit.json").read_text(encoding="utf-8"))
    zero_var_by_target = {
        r["target"]: r["zero_variance_tasters"] for r in prior_audit["target_details"]
    }
    recon = pd.DataFrame(
        {
            "target": targets,
            "reproduced_within_tolerance": [t in reproduced for t in targets],
            "max_abs_error": [
                np.max(np.abs(reconstructed_z[:, j] - y_z[:, j])) for j in range(len(targets))
            ],
            "mae": [
                np.mean(np.abs(reconstructed_z[:, j] - y_z[:, j])) for j in range(len(targets))
            ],
            "zero_variance_tasters": [zero_var_by_target.get(t, 0) for t in targets],
            "basis": [
                "raw taster-wise z-score mean; 38-target audit fingerprint"
                if t in reproduced
                else "raw taster-wise z-score mean; dimension not in verified fingerprint"
                for t in targets
            ],
            "bounded_followup": [
                "Reproduced and used in unique row fingerprint"
                if t in reproduced
                else "Mismatch coincides with >=1 zero-variance taster-target group; source does not reveal official undefined-z handling"
                for t in targets
            ],
        }
    )
    _write_csv(recon, TABLES / "raw_z_reconciliation.csv")
    _write_csv(trans, TABLES / "log10_lod_audit.csv")
    miss = pd.DataFrame(
        {
            "field_name": feature_names,
            "missing_count": np.isnan(X).sum(axis=0),
            "missing_rate": np.isnan(X).mean(axis=0),
            "median_observed_native_scale": np.nanmedian(X, axis=0),
            "zero_count": np.nansum(X == 0, axis=0),
        }
    )
    _write_csv(miss, TABLES / "missingness_concentration_audit.csv")

    # Raw rating facts and independent beer x taster support counts.
    score_counts = pd.DataFrame(
        {
            "grade": np.arange(7),
            "rating_count": np.bincount(raw[targets].to_numpy(int).ravel(), minlength=7),
        }
    )
    _write_csv(score_counts, TABLES / "raw_grade_counts.csv")
    _write_csv(
        raw.groupby("taster").size().rename("rating_rows").reset_index(),
        TABLES / "raw_taster_counts.csv",
    )
    _write_csv(
        raw.groupby("beer_name")
        .agg(
            rating_rows=("taster", "size"),
            unique_tasters=("taster", "nunique"),
            dates=("date", "nunique"),
        )
        .reset_index(),
        TABLES / "raw_beer_rating_support.csv",
    )

    struct = pd.DataFrame(
        [
            {
                "measure": "independent_beers",
                "value": len(chem),
                "source": "official attachment 1.csv",
            },
            {
                "measure": "chemical_features",
                "value": len(feature_names),
                "source": "official attachment 1.csv excluding 3 identifiers",
            },
            {
                "measure": "sensory_targets",
                "value": len(targets),
                "source": "official attachment 4.csv excluding 3 identifiers",
            },
            {
                "measure": "fine_styles",
                "value": pd.Series(styles).nunique(),
                "source": "official attachment 1.csv",
            },
            {"measure": "raw_panel_ratings", "value": len(raw), "source": "author raw sensory v4"},
            {
                "measure": "raw_tasters",
                "value": raw.taster.nunique(),
                "source": "author raw sensory v4",
            },
            {
                "measure": "z_reconciled_dimensions",
                "value": len(reproduced),
                "source": "unique 38-d fingerprint audit",
            },
            {
                "measure": "z_unresolved_dimensions",
                "value": len(targets) - len(reproduced),
                "source": "remaining dimensions not used as mapping authority",
            },
        ]
    )
    _write_csv(struct, TABLES / "data_structure_summary.csv")
    styles_frame = (
        chem["tasting_category_fine"]
        .value_counts()
        .rename_axis("style")
        .reset_index(name="n_beers")
    )
    _write_csv(styles_frame, TABLES / "style_sample_counts.csv")

    # Whole-data descriptive views only; no model fitting or imputation occurs here.
    _plots(
        chem[feature_names].apply(pd.to_numeric, errors="coerce"),
        official[targets],
        styles,
        raw,
        targets,
        trans,
        recon,
        raw_mean,
        reconstructed_z,
        y_z,
    )
    return load_data()


if __name__ == "__main__":
    bundle = build()
    print(
        json.dumps(
            {
                "bundle": str(ARTIFACTS / "data_bundle.npz"),
                "splits_file": str(ARTIFACTS / "splits.npz"),
                "shape_X": list(bundle["X_raw"].shape),
                "shape_y_z": list(bundle["y_z"].shape),
                "raw_grade_rule": "floor(mean + 0.5), ties round upward",
                "z_reconciled_dimensions": 38,
                "z_unresolved_dimensions": 12,
                "split_design": "5 seeds x 3 style-stratified folds; train_0/test_0 are seed 20261027",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
