"""Product-level reference comparisons and hypothesis-generating diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

from .data import LOW, csv_save, json_save


REFERENCES = ('Blond', 'Pils/Lager')
FAMILIES = {
    'higher alcohols': ['isoamyl_alcohol', 'isobutanol', 'phenethyl_alcohol', 'X1.propanol', 'X2.methyl.1.butanol'],
    'ethyl esters': ['ethyl_acetate', 'ethyl_decanoate', 'ethyl_hexanoate', 'ethyl_octanoate', 'ethyl_propionate'],
    'sulfur volatiles': ['DMS', 'DES', 'CS2', 'H2S', 'MeSH'],
    'fermentable sugars': ['GFS'],
    'residual body components': ['glycerol', 'protein.g.L.', 'unfermentables', 'betaglucan.mg.L.'],
    'aldehydes': ['acetaldehyde', 'X3.methylbutanal', 'phenylacetaldehyde', 'furfural', 'X.E..2.nonenal'],
}


def bh_adjust(values):
    p = np.asarray(values, dtype=float)
    indices = np.flatnonzero(np.isfinite(p))
    order = indices[np.argsort(p[indices])]
    out = np.full(p.shape, np.nan)
    if len(order):
        adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
        out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


def quantitative_effect(target, controls, rng, draws=1800, test_exchangeability=False):
    target = np.asarray(pd.Series(target).dropna())
    controls = [np.asarray(pd.Series(values).dropna()) for values in controls]
    if not len(target) or not all(len(values) for values in controls):
        return {'n_low': len(target), 'n_reference': sum(map(len, controls)), 'mean_shift': np.nan}
    target_mean = target.mean()
    reference_mean = np.mean([x.mean() for x in controls])
    means = [rng.choice(x, (draws, len(x)), replace=True).mean(axis=1) for x in controls]
    draws_low = rng.choice(target, (draws, len(target)), replace=True).mean(axis=1)
    draws_diff = draws_low - np.mean(means, axis=0)
    jack = (target.sum() - target) / (len(target) - 1) - reference_mean if len(target) > 1 else np.array([np.nan])
    effect = np.mean([np.sign(target[:, None] - group[None, :]).mean() for group in controls])
    shift = target_mean - reference_mean
    return {
        'n_low': len(target),
        'n_reference': sum(map(len, controls)),
        'mean_low': target_mean,
        'mean_reference': reference_mean,
        'mean_shift': shift,
        'bootstrap_lo': np.quantile(draws_diff, .025),
        'bootstrap_hi': np.quantile(draws_diff, .975),
        'cliff_delta': effect,
        'low_leave_one_min': jack.min(),
        'low_leave_one_max': jack.max(),
        'low_leave_one_same_direction': bool(np.all(np.sign(jack) == np.sign(shift))),
        'p_under_exchangeability': mannwhitneyu(target, controls[0], method='asymptotic').pvalue if test_exchangeability else np.nan,
    }


def effect_table(values, scenarios, kind, rng):
    rows = []
    for name, (target, references) in scenarios.items():
        for field, series in values.items():
            effect = quantitative_effect(
                series.loc[target], [series.loc[group] for group in references], rng,
                test_exchangeability=(len(references) == 1 and kind == 'chemical'),
            )
            rows.append({'reference': name, 'field': field, 'analysis': kind, **effect})
    frame = pd.DataFrame(rows)
    if kind == 'chemical':
        frame['bh_q_under_exchangeability'] = frame.groupby('reference')['p_under_exchangeability'].transform(bh_adjust)
    return frame


def module_values(data, reference):
    origin = data.meta['origin'].fillna('unknown')
    modules = {f'origin: {group}': origin.index[origin.eq(group)].tolist() for group in sorted(origin.unique())}
    modules.update({key: [c for c in fields if c in data.x] for key, fields in FAMILIES.items()})
    for fields in modules.values():
        if 'ethanol..v.v.' in fields:
            fields.remove('ethanol..v.v.')
    x = data.x
    ref = x.loc[reference]
    center = ref.median()
    scale = (ref.quantile(.75) - ref.quantile(.25)).div(1.349)
    scale = scale.where(scale > 1e-8, ref.std())
    standardized = x.sub(center).div(scale.where(scale > 1e-8)).clip(-4, 4)
    values = {name: standardized[fields].mean(axis=1) for name, fields in modules.items() if fields}
    membership = [{'module': name, 'field': field} for name, fields in modules.items() for field in fields]
    return pd.DataFrame(values), pd.DataFrame(membership)


def module_associations(modules, scores, style, rng):
    x = modules.join(scores[['body', 'aftertaste']])
    x = x - x.groupby(style).transform('mean')
    results = []
    groups = [np.flatnonzero(style.to_numpy() == item) for item in style.unique()]
    for col in modules:
        for target in ('body', 'aftertaste'):
            a = rankdata(x[col].to_numpy())
            b = rankdata(x[target].to_numpy())
            aa = a - a.mean()
            bb = b - b.mean()
            norm = np.linalg.norm(aa) * np.linalg.norm(bb)
            if not np.isfinite(norm) or norm == 0:
                continue
            score = float(aa @ bb / norm)
            permuted = np.broadcast_to(bb, (1999, len(bb))).copy()
            for g in groups:
                order = rng.random((len(permuted), len(g))).argsort(axis=1)
                permuted[:, g] = bb[g][order]
            null = (permuted @ aa) / norm
            p = (1 + np.count_nonzero(np.abs(null) >= abs(score))) / (len(null) + 1)
            results.append({'module': col, 'sensory': target, 'within_style_spearman': score, 'p_permute_within_style': p,
                            'products': len(x)})
    out = pd.DataFrame(results)
    out['bh_q'] = bh_adjust(out['p_permute_within_style'])
    return out


def run_diagnosis(data, output):
    rng = np.random.default_rng(12619)
    low = data.style.eq(LOW)
    full = ~low & data.calibrated['ethanol..v.v.'].ge(.5)
    ethanol_low = low & data.calibrated['ethanol..v.v.'].lt(.5)
    blond, pils = (full & data.style.eq(style) for style in REFERENCES)
    main_ref = blond | pils
    scenarios = {
        'equal_Blond_and_Pils': (low, [blond, pils]),
        'Blond': (low, [blond]),
        'Pils_Lager': (low, [pils]),
        'other_full': (low, [full]),
        'strict_ABV_equal_refs': (ethanol_low, [blond, pils]),
    }
    chemical = effect_table(data.x, scenarios, 'chemical', rng)
    additional = data.all_scores[['body', 'aftertaste']].join(
        data.calibrated[['acetaldehyde', 'ethanol..v.v.']].rename(
            columns={'acetaldehyde': 'acetaldehyde_mg_L', 'ethanol..v.v.': 'calibrated_ethanol_percent'}
        )
    )
    sensory = effect_table(additional, scenarios, 'panel_or_calibrated', rng)
    available = data.calibrated.keys().intersection(data.x.columns)
    calibrated_effect = effect_table(data.calibrated[available], scenarios, 'calibrated', rng)
    modules, membership = module_values(data, main_ref)
    module_effect = effect_table(modules, scenarios, 'module', rng)
    correlations = module_associations(modules.loc[main_ref], data.all_scores.loc[main_ref], data.style.loc[main_ref], rng)
    refs = chemical[chemical['reference'].isin(['equal_Blond_and_Pils', 'Blond', 'Pils_Lager', 'other_full'])]
    piv = refs.pivot(index='field', columns='reference', values='mean_shift')
    candidate = refs[refs['reference'].eq('equal_Blond_and_Pils')].set_index('field').copy()
    candidate['direction_same_in_all_predefined_references'] = (np.sign(piv).abs().eq(1).all(axis=1) &
                                                                np.sign(piv).nunique(axis=1).eq(1))
    candidate['absolute_delta'] = candidate['cliff_delta'].abs()
    candidate['display_name'] = data.meta['display_name']
    candidate['role'] = data.meta['role']
    candidate = candidate.sort_values(
        ['direction_same_in_all_predefined_references', 'low_leave_one_same_direction', 'absolute_delta'],
        ascending=False,
    )
    groups = pd.DataFrame({'style': data.style, 'tasting_category': data.prices['tasting_category'], 'low': low,
                           'strict_ABV_low': ethanol_low, 'in_Blond_ref': blond, 'in_Pils_ref': pils, 'in_full_ref': full,
                           'panel_count': data.counts})
    strata = groups.groupby('tasting_category')['low'].agg(['sum', 'size'])
    official_support = (strata['sum'].gt(0) & strata['size'].gt(strata['sum'])).sum()
    tables = {'q1_chemical_effects': chemical, 'q1_sensory_and_acetaldehyde': sensory,
              'q1_calibrated_effects': calibrated_effect, 'q1_module_effects': module_effect,
              'q1_modules': membership, 'q1_mechanism_associations': correlations,
              'q1_ranked_evidence': candidate.reset_index(), 'q1_group_membership': groups.reset_index()}
    for name, frame in tables.items():
        csv_save(frame, output / f'{name}.csv')
    summary = {'low': int(low.sum()), 'strict_low': int(ethanol_low.sum()), 'Blond': int(blond.sum()),
               'Pils_Lager': int(pils.sum()), 'full': int(full.sum()), 'rough_strata_with_both': int(official_support),
               'chemical_fields': data.x.shape[1],
               'concordant_and_leave_one_stable': int(
                    (candidate['direction_same_in_all_predefined_references'] & candidate['low_leave_one_same_direction']).sum()
               ),
               'mechanism_associations': len(correlations), 'comparison_estimand': 'descriptive reference contrasts'}
    json_save(output / 'q1_summary.json', summary)
    return summary

