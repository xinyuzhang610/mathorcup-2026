"""Aggregate paired outer predictions into auditable evaluation tables."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

from .data import csv_save


def score_group(d):
    true = d['style_true']
    risk = d['proxy_true'].astype(int)
    probability = d['proxy_probability'].clip(1e-8, 1-1e-8)
    result = {
        'n_products': d['beer'].nunique(),
        'n_predictions': len(d),
        'positives': d.loc[risk.eq(1), 'beer'].nunique(),
        'style_accuracy': (true == d['style_pred']).mean(),
        'style_macro_f1': f1_score(true, d['style_pred'], average='macro', zero_division=0),
        'style_macro_recall': recall_score(true, d['style_pred'], average='macro', zero_division=0),
        'style_macro_nll': d.assign(nll=-np.log(d['style_truth_prob'].clip(1e-9, 1))).groupby(
            'style_true'
        )['nll'].mean().mean(),
        'sensory_mae': d['sensory_absolute_error'].mean(),
        'sensory_rmse': np.sqrt(d['sensory_squared_error'].mean()),
        'proxy_brier': np.square(probability-risk).mean(),
        'proxy_logloss': (-risk*np.log(probability) - (1-risk)*np.log(1-probability)).mean(),
        'proxy_ap': average_precision_score(risk, probability) if risk.nunique() == 2 else np.nan,
        'proxy_roc_auc': roc_auc_score(risk, probability) if risk.nunique() == 2 else np.nan,
        'rule_violations_mean': d['card_violations'].mean(),
    }
    for field in ('marginal_coverage', 'marginal_simultaneous_coverage', 'joint_coverage', 'cleancal_marginal_coverage',
                  'marginal_width', 'joint_width', 'calibration_n', 'actual_additional_missing', 'total_missing',
                  'card_violations_without_card', 'sensory_abs_error_without_card'):
        if field in d and d[field].notna().any():
            result[field] = d[field].mean()
    return result


def aggregate(d):
    rows = []
    for keys, group in d.groupby(['mechanism', 'rate', 'method'], sort=True):
        rows.append(dict(zip(('mechanism', 'rate', 'method'), keys, strict=True), **score_group(group)))
    return pd.DataFrame(rows)


def reliability(d):
    rows = []
    bins = np.linspace(0, 1, 6)
    for key, g in d.groupby(['mechanism', 'rate']):
        for name in ('proxy_raw', 'proxy_probability'):
            scores = np.minimum(4, np.searchsorted(bins[1:], g[name], side='right'))
            for ids, v in g.groupby(scores):
                rows.append({'mechanism': key[0], 'rate': key[1], 'probability': name, 'bin': ids,
                             'mean_probability': v[name].mean(), 'observed_fraction': v['proxy_true'].mean(),
                             'n': len(v), 'unique_products': v['beer'].nunique()})
    return pd.DataFrame(rows)


def cluster_pair_difference(d, rng):
    rows = []
    candidates = [
        ('graph', 'independent'), ('graph', 'shuffled_graph'), ('joint', 'independent'),
        ('joint_graph', 'graph'), ('independent', 'no_augmentation'), ('published_graph', 'graph'),
        ('selected', 'independent'), ('trees', 'independent'),
    ]
    for key, g in d.groupby(['mechanism', 'rate']):
        individual = g.assign(proxy_error=(g['proxy_probability']-g['proxy_true'])**2,
                              classification_error=(g['style_pred'] != g['style_true']).astype(float))
        for field in ('sensory_absolute_error', 'proxy_error', 'classification_error'):
            paired = individual.pivot_table(index='beer', columns='method', values=field)
            for a, b in candidates:
                dif = (paired[a] - paired[b]).dropna().to_numpy()
                sampling = rng.integers(0, len(dif), (1500, len(dif)))
                boot = dif[sampling].mean(axis=1)
                rows.append({'mechanism': key[0], 'rate': key[1], 'measure': field, 'candidate': a,
                             'control': b, 'difference': dif.mean(), 'lo95': np.quantile(boot, .025),
                             'hi95': np.quantile(boot, .975), 'products': len(dif)})
    return pd.DataFrame(rows)


def selected_detail(output, sensory_names, style_names, risk_thresholds):
    with np.load(output / 'q2_predictions.npz', allow_pickle=False) as loaded:
        fields = {k: loaded[k] for k in loaded.files}
    rows, class_rows, proxy_rows = [], [], []
    for mechanism, rate in sorted(set(zip(fields['mechanism'], fields['rate']))):
        keep = (fields['mechanism'] == mechanism) & (fields['rate'] == rate)
        id_count = np.unique(fields['beer'][keep]).size
        true = fields['sensory_truth'][keep]
        pred = fields['sensory_prediction'][keep]
        a = fields['marginal_lo'][keep]
        b = fields['marginal_hi'][keep]
        for j, name in enumerate(sensory_names):
            actual, fitted = true[:, j], pred[:, j]
            rows.append({'mechanism': mechanism, 'rate': rate, 'field': name, 'n_products': id_count,
                         'mae': np.abs(actual - fitted).mean(), 'rmse': np.sqrt(np.square(actual-fitted).mean()),
                         'coverage': ((actual >= a[:, j]-1e-6) & (actual <= b[:, j]+1e-6)).mean(),
                         'width': (b[:, j]-a[:, j]).mean()})
        actual_class = fields['style_index'][keep]
        guess = fields['style_probability'][keep].argmax(axis=1)
        for j, name in enumerate(style_names):
            group = actual_class == j
            class_rows.append({'mechanism': mechanism, 'rate': rate, 'style': name,
                               'n_products': len(np.unique(fields['beer'][keep][group])),
                               'recall': (guess[group] == j).mean(), 'n_predicted': int((guess == j).sum())})
        p = fields['proxy_calibrated'][keep].astype(float)
        raw = fields['proxy_raw'][keep].astype(float)
        for j, threshold in enumerate(risk_thresholds):
            risk = fields['proxy_severity'][keep] > threshold
            proxy_rows.append({'mechanism': mechanism, 'rate': rate, 'threshold': threshold,
                               'positives': len(np.unique(fields['beer'][keep][risk])),
                               'raw_brier': np.square(raw[:, j] - risk).mean(),
                               'calibrated_brier': np.square(p[:, j] - risk).mean(),
                               'raw_ap': average_precision_score(risk, raw[:, j]) if len(np.unique(risk)) == 2 else np.nan,
                               'calibrated_ap': average_precision_score(risk, p[:, j]) if len(np.unique(risk)) == 2 else np.nan})
        if np.any((b-a) < -1e-6):
            raise ValueError('prediction interval bounds reversed')
    for name, frame in (('q2_sensory_by_field', rows), ('q2_by_class', class_rows), ('q2_risk_thresholds', proxy_rows)):
        csv_save(pd.DataFrame(frame), output / f'{name}.csv')


def score(output, data_schema, risk_thresholds):
    d = pd.read_csv(output / 'q2_by_product.csv')
    benefit = {'style_macro_f1': True, 'sensory_mae': False, 'proxy_brier': False, 'proxy_ap': True}
    all_stats = aggregate(d)
    for column, higher in benefit.items():
        base = all_stats[all_stats['mechanism'].eq('mcar') & all_stats['rate'].eq(0)].set_index('method')[column]
        baseline = all_stats['method'].map(base)
        decline = baseline - all_stats[column] if higher else all_stats[column] - baseline
        all_stats[column + '_decline_percent'] = 100 * decline / baseline.where(baseline.ge(.01))
    csv_save(all_stats, output / 'q2_metrics.csv')
    csv_save(cluster_pair_difference(d, np.random.default_rng(1143)), output / 'q2_paired_contrasts.csv')
    sel = d[d['method'].eq('selected')]
    csv_save(reliability(sel), output / 'q2_reliability.csv')
    no_abv = pd.read_csv(output / 'q2_no_ethanol.csv')
    with_abv = d[(d['repeat'] == 0) & d['mechanism'].eq('mcar') & d['method'].isin(no_abv['method'].unique())]
    abv = pd.concat([aggregate(p).assign(case=label) for p, label in (
        (no_abv, 'exclude_ethanol'), (with_abv, 'with_ethanol')
    )], ignore_index=True)
    csv_save(abv, output / 'q2_ethanol_sensitivity.csv')
    selected_detail(output, data_schema['sensory_names'], data_schema['style_names'], risk_thresholds)
    return all_stats

