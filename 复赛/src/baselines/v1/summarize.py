"""Aggregate experiment tables from saved out-of-fold predictions."""

import argparse
import json
from pathlib import Path

from src.data import PROJECT, RISK_THRESHOLDS
from src.score import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PROJECT / 'results')
    args = parser.parse_args()
    schema = json.loads((args.input / 'schema.json').read_text('utf-8'))
    scores = score(args.input, schema, RISK_THRESHOLDS)
    print(scores.query("mechanism == 'mcar' and method == 'selected'")[
        ['rate','style_macro_f1','sensory_mae','proxy_brier','marginal_coverage','joint_coverage']
    ].to_string(index=False))


if __name__ == '__main__':
    main()

