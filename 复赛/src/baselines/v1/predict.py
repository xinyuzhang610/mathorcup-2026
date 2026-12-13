"""Run a saved research predictor on an attachment-1-scale chemical CSV."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import PROJECT, RATES, csv_save, json_save, rule_project
from src.models import MECHANISMS, projection_risk, relevance_calibrate


def run_predict(input_file, output_dir, model_file, mechanism, rate):
    model = joblib.load(model_file)
    raw = pd.read_csv(input_file, dtype={'beer': str})
    if raw.empty:
        raise ValueError('input CSV has no products')
    cols = model['chemistry_fields']
    if not set(cols).intersection(raw.columns):
        raise ValueError('input contains no recognized chemical fields')
    x = raw.reindex(columns=cols).apply(pd.to_numeric, errors='raise').to_numpy(float)
    if np.isinf(x).any():
        raise ValueError('infinite chemical values are not supported')
    choices = model['choices']
    (marginal, joint), calibration = model['calibration'][(mechanism, rate)]
    if model.get('extended'):
        graph_style, graph_sensory, _ = model['models']['graph'].predict(x)
        tree_style, tree_sensory, _ = model['models']['trees'].predict(x)
        style = rate*graph_style + (1-rate)*tree_style
        sensory = rule_project(rate*graph_sensory + (1-rate)*tree_sensory, model['rules'])
        component = sensory[:, model['risk_component_indices']]
        proxy = .5*projection_risk(component, calibration, 1.0) + .5*model['proxy_prior'][1]
    else:
        result = {name: model['models'][name].predict(x) for name in set(choices.values())}
        style = result[choices['style']][0]
        sensory = rule_project(result[choices['sensory']][1], model['rules'])
        proxy = relevance_calibrate(result[choices['proxy']][2][:, 1], calibration[1])
    lo, hi = np.clip(sensory-marginal, 0, 6), np.clip(sensory+marginal, 0, 6)
    jl, jh = np.clip(sensory-joint*model['scales'], 0, 6), np.clip(sensory+joint*model['scales'], 0, 6)
    missing = 1.0 - np.isfinite(x).mean(axis=1)
    within_missingness = np.abs(missing-rate) <= .12
    ids = raw['beer'] if 'beer' in raw else pd.Series(np.arange(1, len(raw)+1))
    profile = pd.DataFrame({'beer_or_input_row': ids, 'predicted_style': np.asarray(model['classes'])[style.argmax(axis=1)],
                            'style_probability': style.max(axis=1), 'observed_chemical_fields': np.isfinite(x).sum(axis=1),
                            'missing_fraction': missing, 'calibration_scenario_fraction_compatible': within_missingness,
                            'sensory_proxy_probability_gt_1': proxy})
    profile = pd.concat([profile, pd.DataFrame(style, columns=['p_style_' + name for name in model['classes']])], axis=1)
    sensory_results = pd.DataFrame({'beer_or_input_row': np.repeat(ids.to_numpy(), sensory.shape[1]),
                                    'attribute': np.tile(model['sensory_fields'], len(x)),
                                    'expected_mean_0_to_6': sensory.ravel(), 'marginal_90_lo': lo.ravel(),
                                    'marginal_90_hi': hi.ravel(), 'joint_90_lo': jl.ravel(), 'joint_90_hi': jh.ravel()})
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_save(profile, output_dir / 'style_and_proxy.csv')
    csv_save(sensory_results, output_dir / 'sensory_and_intervals.csv')
    json_save(output_dir / 'prediction_conditions.json', {'models': choices, 'requested_mask_mechanism': mechanism,
              'requested_added_missing_rate': rate, 'coverage_target': 1-model['alpha'],
              'exploratory_extension': bool(model.get('extended')),
              'risk_semantics': 'any of five trained-panel product means >1 (research proxy)',
              'validated_population': 'held-out commercial beer products in the same cohort, not production batches',
              'missing_columns': sorted(set(cols)-set(raw.columns)), 'input_rows': len(raw)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, default=PROJECT / 'results' / 'prototype.joblib')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results' / 'predicted')
    parser.add_argument('--mechanism', choices=MECHANISMS, default='mcar')
    parser.add_argument('--rate', choices=RATES, type=float, default=0.)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run_predict(args.input, args.output, args.model, args.mechanism, args.rate)


if __name__ == '__main__':
    main()

