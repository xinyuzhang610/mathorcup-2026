"""Reproduce the two research questions using the pinned local Python environment."""

import argparse
from pathlib import Path
import platform
import time

from threadpoolctl import threadpool_limits

from src.data import PROJECT, json_save, labels_export, load_data
from src.diagnosis import run_diagnosis
from src.warning import fit_deployment, run_warning


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=PROJECT / 'results')
    cli.add_argument('--part', choices=('all', 'q1', 'q2', 'deployment'), default='all')
    cli.add_argument('--repeats', type=int, choices=(1, 2, 3), default=3)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data = load_data()
    labels_export(data, args.output)
    json_save(args.output / 'input_manifest.json', data.provenance)
    json_save(args.output / 'schema.json', {
        'style_names': data.class_names, 'sensory_names': data.y.columns.tolist(), 'chemical_names': data.x.columns.tolist(),
        'card_edges': data.rules, 'n_products': len(data.x), 'n_panel_records': int(data.counts.sum()),
        'label_card_violations': int(sum((data.y.iloc[:, b] > data.y.iloc[:, a] + 1e-8).sum() for a, b in data.rules)),
        'python': platform.python_version(), 'os': platform.platform(),
    })
    started = time.monotonic()
    with threadpool_limits(limits=2):
        if args.part in ('all', 'q1'):
            print(run_diagnosis(data, args.output), flush=True)
        if args.part in ('all', 'q2'):
            run_warning(data, args.output, args.repeats)
        if args.part in ('all', 'deployment'):
            fit_deployment(data, args.output)
    json_save(args.output / f'run_{args.part}.json', {'part': args.part, 'repeats': args.repeats,
                                                     'elapsed_s': round(time.monotonic()-started, 2)})


if __name__ == '__main__':
    main()

