"""Read official attachments and the identity-verified public panel addition."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent.parent
INPUTS = PROJECT / 'inputs'
SOURCE = INPUTS / 'official' if INPUTS.exists() else ROOT / '2026年MathorCup大数据挑战赛-赛道A复赛'
EVIDENCE = INPUTS / 'evidence' if INPUTS.exists() else ROOT / 'semifinal/official_research/evidence'
FEATURE_DICTIONARY = INPUTS / 'evidence/feature_dictionary.csv' if INPUTS.exists() else ROOT / 'solution/tables/feature_dictionary.csv'
CHEMICAL_ALIASES = INPUTS / 'evidence/a_chemical_name_map.csv' if INPUTS.exists() else ROOT / 'analysis/preparation/tables/a_chemical_name_map.csv'
LOW = 'Low/No alcohol'
GROUPS = ('malt', 'hops', 'esters')
RATES = (0.0, 0.3, 0.5, 0.7)
RISK_FIELDS = ('dms', 'diacetyl', 'X4vg', 't2n', 'stale_hops')
EXCLUDED = tuple(
    f'{prefix}_{label}'
    for prefix in ('A', 'F')
    for label in ('malt_cara', 'malt_burn', 'hops_noble', 'hops_woody', 'esters_flower')
)
RISK_THRESHOLDS = (0.5, 1.0, 1.5)
FIELDS = {'DMS': 19.0, 'X2.3.butanedione': 0.09, 'X4VG': 0.20, 'X.E..2.nonenal': 0.0001}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_save(file, obj):
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = file.with_suffix(file.suffix + '.pending')
    tmp.write_text(text + '\n', encoding='utf-8')
    tmp.replace(file)


def csv_save(df, file):
    tmp = file.with_suffix(file.suffix + '.pending')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(file)


def verify_inputs():
    evidence = EVIDENCE
    entries = pd.read_csv(evidence / 'ATTACHMENT_SHA256.csv')
    output = {}
    for row in entries.itertuples():
        digest_value = digest(SOURCE / '附件' / row.name)
        if digest_value != row.semifinal_sha256:
            raise ValueError(f'official attachment changed: {row.name}')
        output[row.name] = digest_value
    trace = json.loads((evidence / 'DATA_AUDIT_RESULTS.json').read_text('utf-8'))
    additions = {
        'official_prompt': (SOURCE / trace['paper']['name'], trace['paper']['sha256']),
        'public_panel_v5': (evidence / 'zenodo_v5_raw_sensory.csv', trace['raw_panel']['sha256']),
    }
    for name, (path, expected) in additions.items():
        output[name] = digest(path)
        if output[name] != expected:
            raise ValueError(f'source changed: {name}')
    output['feature_dictionary'] = digest(FEATURE_DICTIONARY)
    output['verified_panel_crosswalk'] = digest(evidence / 'PANEL_ID_CROSSWALK.csv')
    bundled = INPUTS / 'BUNDLED_SHA256.json'
    if bundled.exists():
        manifest = json.loads(bundled.read_text('utf-8'))
        for path, expected in manifest.items():
            if digest(INPUTS/path) != expected:
                raise ValueError(f'packaged input changed: {path}')
    return output


@dataclass
class BeerData:
    x: pd.DataFrame
    style: pd.Series
    y: pd.DataFrame
    all_scores: pd.DataFrame
    standard_scores: pd.DataFrame
    counts: pd.Series
    meta: pd.DataFrame
    calibrated: pd.DataFrame
    prices: pd.DataFrame
    graph: pd.DataFrame
    rules: tuple
    provenance: dict

    @property
    def proxy(self):
        return self.all_scores[list(RISK_FIELDS)].max(axis=1)

    @property
    def class_names(self):
        return sorted(self.style.unique())


def load_data():
    provenance = verify_inputs()
    attachment = SOURCE / '附件'
    chem = pd.read_csv(attachment / '1.csv').set_index('beer').sort_index()
    standard = pd.read_csv(attachment / '4.csv').set_index('beer').loc[chem.index].drop(
        columns=['beer_id', 'tasting_category_fine']
    )
    meta = pd.read_csv(FEATURE_DICTIONARY).set_index('field_name')
    data_fields = chem.columns[2:]
    if set(data_fields) != set(meta.index):
        raise ValueError('feature dictionary does not cover attachment 1')
    index = meta.loc[data_fields].query("role not in ['derived', 'internal_standard']").index
    x = chem.loc[:, index].astype(float)
    raw = pd.read_csv(EVIDENCE / 'zenodo_v5_raw_sensory.csv', encoding='cp1252').rename(
        columns={'A_ester_fruity': 'A_esters_fruity', 'F_ester_fruity': 'F_esters_fruity'}
    )
    crosswalk = pd.read_csv(EVIDENCE / 'PANEL_ID_CROSSWALK.csv')
    if not (crosswalk['v5_id'] == crosswalk['official_beer_via_v5']).all():
        raise ValueError('v5 panel requires explicit crosswalk')
    grouped = raw.groupby('beer_name')
    scores = grouped[list(standard.columns)].mean().loc[chem.index]
    y = scores.drop(columns=list(EXCLUDED))
    if y.shape != (250, 40) or not y.notna().all(axis=None) or not y.ge(0).all(axis=None) or not y.le(6).all(axis=None):
        raise ValueError('unexpected sensory label schema or range')

    card = pd.read_csv(EVIDENCE / 'CARD_FIELD_MAP.csv')
    parent_cells = card.set_index('card_output_cell')['official_attachment4_target'].to_dict()
    rules = tuple(
        (y.columns.get_loc(parent_cells.get(row.parent_group_score_cell)), y.columns.get_loc(row.official_attachment4_target))
        for row in card.itertuples()
        if parent_cells.get(row.parent_group_score_cell) in y.columns and row.official_attachment4_target in y.columns
    )
    if not rules:
        raise ValueError('no recognized sensory card hierarchy')
    prices = pd.read_excel(attachment / '8.xlsx', sheet_name='Beer Prices').set_index('beer').loc[chem.index]
    calibrated = pd.read_excel(attachment / '8.xlsx', sheet_name='Calibrated chemical dataset').set_index('beer').loc[chem.index]
    g_full = pd.read_csv(attachment / '2.csv', index_col=0)
    lookup = pd.read_csv(CHEMICAL_ALIASES)
    columns = dict(zip(lookup['display_name'], lookup['field_name'], strict=True))
    graph = g_full.rename(index=columns, columns=columns).loc[index, index]
    return BeerData(x, chem['tasting_category_fine'], y, scores, standard, grouped.size().loc[chem.index],
                    meta.loc[index], calibrated, prices, graph, rules, provenance)


def rule_project(values, rules):
    """Euclidean projection onto range and parent >= child constraints by Dykstra."""
    values = np.array(values, dtype=float, copy=True)
    box_residual = np.zeros_like(values)
    edge_residual = np.zeros((len(values), len(rules)), dtype=float)
    for _ in range(80):
        previous = values.copy()
        updated = values + box_residual
        values = updated.clip(0.0, 6.0)
        box_residual = updated - values
        for j, (parent, child) in enumerate(rules):
            a = values[:, parent] - edge_residual[:, j]
            b = values[:, child] + edge_residual[:, j]
            adjustment = np.maximum((b - a) / 2.0, 0.0)
            values[:, parent] = a + adjustment
            values[:, child] = b - adjustment
            edge_residual[:, j] = adjustment
        if np.abs(previous - values).max() < 1e-8:
            break
    return values.clip(0, 6)


def labels_export(data, output):
    targets = pd.DataFrame({'field': data.all_scores.columns})
    targets['used_40'] = targets['field'].isin(data.y.columns)
    targets['defect_proxy_component'] = targets['field'].isin(RISK_FIELDS)
    targets['scale'] = 'mean of original 0–6 trained-panel grades per product'
    targets['score_source'] = 'Zenodo v5 raw ratings joined by verified beer_name/beer'
    csv_save(targets, output / 'sensory_targets.csv')
    ref = data.calibrated[list(FIELDS)].copy()
    # Source-coded zeros and missing cells are not certified below-threshold values.
    verified = ref.gt(0) & ref.notna()
    events = ref.gt(pd.Series(FIELDS)).where(verified).astype('boolean')
    for field in FIELDS:
        ref[field + '_reference_event'] = events[field].astype('Int64')
    ref['any_verified_chemical_positive'] = events.fillna(False).any(axis=1).astype(int)
    ref['partial_reference_union_state'] = np.where(ref['any_verified_chemical_positive'].eq(1),
                                                    'reference_proxy_positive', 'unknown')
    ref['reference_union_semantics'] = (
        'partial chemical reference, including a literature sensitivity point for trans-2-nonenal; '
        'Stale hops has no calibrated chemical reference event'
    )
    ref = ref.join(data.all_scores[list(RISK_FIELDS)].add_prefix('mean_'))
    ref['panel_count'] = data.counts
    for threshold in RISK_THRESHOLDS:
        ref[f'panel_proxy_gt_{threshold:g}'] = data.proxy.gt(threshold).astype(int)
    csv_save(ref.reset_index(), output / 'risk_label_evidence.csv')

