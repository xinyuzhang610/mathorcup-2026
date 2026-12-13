"""Nested evaluation, independent calibration, and a saved research predictor."""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import RATES, RISK_THRESHOLDS, csv_save, json_save, rule_project
from .models import (
    EXPERIMENTS, HEADS, MECHANISMS, SELECTABLE, conformal_cuts, fit_model,
    logistic_calibrator, make_masks, masked, relevance_calibrate, scale_from_train,
)


PRIMARY_RISK = 1
OUTER_SEEDS = (7127, 10423, 12539)
ALPHA = .10


def reserve(indices, styles, seed, fraction):
    rng = np.random.default_rng(seed)
    selection = []
    for style in np.unique(styles[indices]):
        members = rng.permutation(indices[styles[indices] == style])
        if len(members) >= 2:
            n = min(len(members) - 1, max(1, round(fraction * len(members))))
            selection.extend(members[:n])
    held = np.sort(selection)
    return np.setdiff1d(indices, held), held


def style_loss(prob, labels):
    losses = -np.log(prob[np.arange(len(labels)), labels].clip(1e-9, 1))
    return np.mean([losses[labels == k].mean() for k in np.unique(labels)])


def inner_components(fit, validation, scenarios, x, style, y, severity, origin, graph, rules, seed):
    fit_masks = make_masks(x[fit], origin, 'mcar', seed + 100)
    val_masks = make_masks(x[validation], origin, 'mcar', seed + 200)
    rows = []
    actual_proxy = severity[validation] > RISK_THRESHOLDS[PRIMARY_RISK]
    for name in scenarios:
        model = fit_model(name, x[fit], style[fit], y[fit], severity[fit], len(np.unique(style)), fit_masks, graph)
        for rate in RATES:
            p_style, sensory, risk = model.predict(masked(x[validation], val_masks[rate]))
            sensory = rule_project(sensory, rules)
            rows.append({'method': name, 'rate': rate, 'style': style_loss(p_style, style[validation]),
                         'sensory': np.abs(sensory-y[validation]).mean(),
                         'proxy': np.mean((risk[:, PRIMARY_RISK] - actual_proxy)**2)})
    scores = pd.DataFrame(rows)
    losses = scores[scores['method'].isin(SELECTABLE)].groupby('method', sort=False)[list(HEADS)].mean()
    choice = losses.idxmin().to_dict()
    return choice, scores


def visible_support(x):
    return np.isfinite(x).sum(axis=1)


def scalar_metrics(fold, repeat, mechanism, rate, method, ids, outcomes, preds, available, edge_violations):
    style, y, severity = outcomes
    p_style, sensory, risk = preds
    local = np.arange(len(style))
    error = sensory - y
    outcome = severity > RISK_THRESHOLDS[PRIMARY_RISK]
    return pd.DataFrame({
        'repeat': repeat, 'fold': fold, 'mechanism': mechanism, 'rate': rate, 'method': method, 'beer': ids,
        'observed_fields': available, 'style_true': style, 'style_pred': np.argmax(p_style, axis=1),
        'style_truth_prob': p_style[local, style], 'sensory_absolute_error': np.abs(error).mean(axis=1),
        'sensory_squared_error': np.square(error).mean(axis=1), 'proxy_true': outcome, 'proxy_probability': risk[:, PRIMARY_RISK],
        'card_violations': edge_violations,
    })


def violations(y, rules):
    return np.column_stack([y[:, child] > y[:, parent] + 1e-7 for parent, child in rules]).sum(axis=1)


def prediction_columns(style, sensory, risk, joined, dtype=np.float32):
    return {'style_probability': style.astype(dtype), 'sensory_prediction': sensory.astype(dtype),
            'proxy_raw': risk.astype(dtype), **joined}


def fit_fold(data, x, style, y, severity, train, test, repeat, fold, seed, no_abv=False):
    outer_scenarios = EXPERIMENTS if not no_abv else ('independent', 'graph', 'joint_graph')
    if no_abv:
        idx = [j for j, item in enumerate(data.x.columns) if item != 'ethanol..v.v.']
    else:
        idx = list(range(x.shape[1]))
    if len(set(train) & set(test)):
        raise ValueError('outer fold leaks product identity')
    xb = x[:, idx]
    origin = data.meta['origin'].fillna('unknown').to_numpy()[idx]
    graph = data.graph.to_numpy()[np.ix_(idx, idx)]
    dev, calibration = reserve(train, style, seed + 17, .20)
    fit, validation = reserve(dev, style, seed + 23, .23)
    if len(set(calibration) & set(dev)) or len(set(validation) & set(fit)):
        raise ValueError('calibration or validation is not disjoint')
    choice, inner = inner_components(fit, validation, outer_scenarios, xb, style, y, severity, origin, graph,
                                     data.rules, seed)
    inner = inner.assign(repeat=repeat, fold=fold)
    train_masks = make_masks(xb[dev], origin, 'mcar', seed + 500)
    models = {name: fit_model(name, xb[dev], style[dev], y[dev], severity[dev],
                             len(data.class_names), train_masks, graph) for name in outer_scenarios}
    scales = np.std(y[dev], axis=0).clip(.15, None)
    median, scale, _, _ = scale_from_train(xb[dev])
    rates_by_mechanism = [('mcar', rate) for rate in RATES] if no_abv else [
        (mechanism, rate) for mechanism, rate in product(MECHANISMS, RATES) if mechanism == 'mcar' or rate > 0
    ]
    cal_masks, test_masks = {}, {}
    for j, mech in enumerate(MECHANISMS):
        cal_masks[mech] = make_masks(xb[calibration], origin, mech, seed + 70 + j, median, scale)
        test_masks[mech] = make_masks(xb[test], origin, mech, seed + 80 + j, median, scale)
    ids = data.x.index.to_numpy()
    outcome = (style[test], y[test], severity[test])
    rows, detail = [], []
    baseline_cal = models[choice['sensory']].predict(xb[calibration])[1]
    baseline_cal = rule_project(baseline_cal, data.rules)
    baseline_cut, _ = conformal_cuts(y[calibration], baseline_cal, scales, alpha=ALPHA)
    for mechanism, rate in rates_by_mechanism:
        cal_input = masked(xb[calibration], cal_masks[mechanism][rate])
        test_input = masked(xb[test], test_masks[mechanism][rate])
        available = visible_support(test_input)
        fitted = {}
        for name, model in models.items():
            ps, pred, pr = model.predict(test_input)
            raw = pred.clip(0, 6)
            projected = rule_project(pred, data.rules)
            rows.append(scalar_metrics(fold, repeat, mechanism, rate, name, ids[test], outcome,
                                       (ps, projected, pr), available, violations(projected, data.rules)))
            fitted[name] = (ps, raw, projected, pr)
        sty = fitted[choice['style']][0]
        sens_no_card, sens = fitted[choice['sensory']][1:3]
        proxy = fitted[choice['proxy']][3]
        cal_sens = rule_project(models[choice['sensory']].predict(cal_input)[1], data.rules)
        marginal, joint = conformal_cuts(y[calibration], cal_sens, scales, ALPHA)
        cal_prob = models[choice['proxy']].predict(cal_input)[2]
        cal_risk = [logistic_calibrator(cal_prob[:, j], severity[calibration] > threshold)
                    for j, threshold in enumerate(RISK_THRESHOLDS)]
        calibrated = np.column_stack([relevance_calibrate(proxy[:, j], cal_risk[j]) for j in range(len(RISK_THRESHOLDS))])
        lower, upper = (sens - marginal).clip(0, 6), (sens + marginal).clip(0, 6)
        joint_lo, joint_hi = (sens-joint*scales).clip(0, 6), (sens+joint*scales).clip(0, 6)
        final = scalar_metrics(fold, repeat, mechanism, rate, 'selected', ids[test], outcome,
                               (sty, sens, calibrated), available, violations(sens, data.rules))
        inside = (outcome[1] >= lower) & (outcome[1] <= upper)
        within_joint = (outcome[1] >= joint_lo) & (outcome[1] <= joint_hi)
        clean_coverage = np.abs(outcome[1] - sens) <= baseline_cut + 1e-10
        final = final.assign(
            proxy_raw=proxy[:, PRIMARY_RISK], marginal_coverage=inside.mean(axis=1),
            marginal_simultaneous_coverage=inside.all(axis=1), joint_coverage=within_joint.all(axis=1),
            cleancal_marginal_coverage=clean_coverage.mean(axis=1), marginal_width=(upper-lower).mean(axis=1),
            joint_width=(joint_hi-joint_lo).mean(axis=1), calibration_n=len(calibration),
            sensory_abs_error_without_card=np.abs(sens_no_card-y[test]).mean(axis=1),
            card_violations_without_card=violations(sens_no_card, data.rules),
            selected_style=choice['style'], selected_sensory=choice['sensory'], selected_proxy=choice['proxy'],
            actual_additional_missing=test_masks[mechanism][rate].sum(axis=1) / visible_support(xb[test]),
            total_missing=1.0 - available / xb.shape[1],
        )
        rows.append(final)
        detail.append(prediction_columns(sty, sens, proxy, {
            'beer': ids[test], 'mechanism': np.repeat(mechanism, len(test)), 'rate': np.repeat(rate, len(test)),
            'marginal_lo': lower.astype('float32'), 'marginal_hi': upper.astype('float32'),
            'joint_lo': joint_lo.astype('float32'), 'joint_hi': joint_hi.astype('float32'),
            'proxy_calibrated': calibrated.astype('float32'), 'sensory_truth': y[test].astype('float32'),
            'proxy_severity': severity[test].astype('float32'), 'style_index': style[test],
            'repeat': np.repeat(repeat, len(test)), 'fold': np.repeat(fold, len(test)),
            'interval_rule_applied': np.ones(len(test), dtype=bool),
        }))
    partition = {
        'repeat': repeat, 'fold': fold, 'seed': seed, 'fit_beers': ids[fit].tolist(),
        'validation_beers': ids[validation].tolist(), 'dev_beers': ids[dev].tolist(),
        'calibration_beers': ids[calibration].tolist(), 'test_beers': ids[test].tolist(), 'selected': choice,
    }
    return pd.concat(rows, ignore_index=True), inner, detail, partition


def summary_inputs(data):
    return (data.x.to_numpy(), pd.Categorical(data.style, categories=data.class_names).codes,
            data.y.to_numpy(), data.proxy.to_numpy())


def save_chunks(detail, destination):
    columns = {key: np.concatenate([block[key] for block in detail]) for key in detail[0]}
    tmp = destination.with_suffix('.pending.npz')
    np.savez_compressed(tmp, **columns)
    tmp.replace(destination)


def run_warning(data, output, repeats=3):
    x, style, y, sev = summary_inputs(data)
    checkpoint = output / 'folds'
    checkpoint.mkdir(exist_ok=True)
    main_parts, inner_parts, details, partitions = [], [], [], []
    for repeat, seed in enumerate(OUTER_SEEDS[:repeats]):
        split = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(split.split(x, style)):
            base = checkpoint / f'r{repeat}_f{fold}'
            result, inner, detail, partition = fit_fold(data, x, style, y, sev, train, test, repeat, fold, seed+37*fold)
            csv_save(result, base.with_suffix('.csv'))
            csv_save(inner, checkpoint / f'{base.name}_inner.csv')
            save_chunks(detail, base.with_suffix('.npz'))
            json_save(base.with_suffix('.json'), partition)
            main_parts.append(result)
            inner_parts.append(inner)
            details.extend(detail)
            partitions.append(partition)
            print(f'outer repeat {repeat + 1}/{repeats} fold {fold + 1}/3 complete {partition["selected"]}', flush=True)
    csv_save(pd.concat(main_parts, ignore_index=True), output / 'q2_by_product.csv')
    csv_save(pd.concat(inner_parts, ignore_index=True), output / 'q2_inner_selection.csv')
    save_chunks(details, output / 'q2_predictions.npz')
    json_save(output / 'q2_partitions.json', partitions)
    extra = []
    for fold, (train, test) in enumerate(StratifiedKFold(n_splits=3, shuffle=True, random_state=OUTER_SEEDS[0]).split(x, style)):
        result, _, _, _ = fit_fold(data, x, style, y, sev, train, test, 0, fold, OUTER_SEEDS[0]+37*fold, no_abv=True)
        extra.append(result)
    csv_save(pd.concat(extra, ignore_index=True), output / 'q2_no_ethanol.csv')
    fifth = style_holdout(data, x, style, y, sev)
    csv_save(fifth, output / 'q2_leave_style.csv')
    print('blocked style and no-ethanol diagnostics complete', flush=True)


def style_holdout(data, x, style, y, severity):
    origin = data.meta['origin'].fillna('unknown').to_numpy()
    rows = []
    for style_name in ('Blond', 'Pils/Lager', 'Low/No alcohol'):
        test = np.flatnonzero(data.style.to_numpy() == style_name)
        train = np.flatnonzero(data.style.to_numpy() != style_name)
        fit = make_masks(x[train], origin, 'mcar', 169)
        hidden = make_masks(x[test], origin, 'mcar', 170)
        for name in ('prior', 'independent', 'graph', 'joint_graph'):
            model = fit_model(name, x[train], style[train], y[train], severity[train], len(data.class_names), fit)
            for rate in (0., .5):
                _, sensory, proxy = model.predict(masked(x[test], hidden[rate]))
                e = np.abs(rule_project(sensory, data.rules)-y[test]).mean(axis=1)
                rows.append({'held_style': style_name, 'n': len(test), 'method': name, 'rate': rate,
                             'sensory_mae': float(e.mean()), 'proxy_brier': np.square(
                                 proxy[:, PRIMARY_RISK] - (severity[test] > RISK_THRESHOLDS[PRIMARY_RISK])
                             ).mean()})
    return pd.DataFrame(rows)


def fit_deployment(data, output):
    x, style, y, severity = summary_inputs(data)
    all_rows = np.arange(len(x))
    origin = data.meta['origin'].fillna('unknown').to_numpy()
    seed = 28423
    dev, calib = reserve(all_rows, style, seed, .23)
    fit, val = reserve(dev, style, seed+1, .2)
    choices, scores = inner_components(fit, val, EXPERIMENTS, x, style, y, severity, origin,
                                       data.graph.to_numpy(), data.rules, seed+2)
    masks = make_masks(x[dev], origin, 'mcar', seed+3)
    models = {name: fit_model(name, x[dev], style[dev], y[dev], severity[dev], len(data.class_names), masks)
              for name in set(choices.values())}
    scales = y[dev].std(axis=0).clip(.15, None)
    median, scale, _, _ = scale_from_train(x[dev])
    calibration = {}
    for i, mechanism in enumerate(MECHANISMS):
        masks = make_masks(x[calib], origin, mechanism, seed+50+i, median, scale)
        for rate in RATES:
            hidden = masked(x[calib], masks[rate])
            ys = rule_project(models[choices['sensory']].predict(hidden)[1], data.rules)
            prob = models[choices['proxy']].predict(hidden)[2]
            cuts = conformal_cuts(y[calib], ys, scales, ALPHA)
            risks = [logistic_calibrator(prob[:, j], severity[calib] > threshold)
                     for j, threshold in enumerate(RISK_THRESHOLDS)]
            calibration[(mechanism, rate)] = (cuts, risks)
    bundle = {'deployment_data_semantics': 'beer-product proxy, not validated batch risk',
              'choices': choices, 'models': models, 'calibration': calibration, 'rules': data.rules,
              'scales': scales, 'chemistry_fields': data.x.columns.tolist(), 'classes': data.class_names,
              'sensory_fields': data.y.columns.tolist(), 'alpha': ALPHA, 'thresholds': RISK_THRESHOLDS,
              'fit_beers': data.x.index[dev].tolist(), 'calibration_beers': data.x.index[calib].tolist()}
    joblib.dump(bundle, output / 'prototype.joblib', compress=3)
    csv_save(scores, output / 'deployment_inner_selection.csv')
    json_save(output / 'deployment_manifest.json', {k: bundle[k] for k in (
        'deployment_data_semantics', 'choices', 'chemistry_fields', 'classes', 'sensory_fields',
        'alpha', 'thresholds', 'fit_beers', 'calibration_beers'
    )})
    return bundle

