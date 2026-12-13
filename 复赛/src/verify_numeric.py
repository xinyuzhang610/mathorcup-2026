"""Check the submitted frozen results without retraining."""
import argparse
import json

from common import load, partitions, positions
from verify_v4 import verify_aggregate, verify_budgets, verify_math


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-official", action="store_true")
    args = parser.parse_args()
    trials, summaries = verify_aggregate()
    result = {"trial_rows": len(trials), "aggregate_rows": summaries, "quadrature_delta": verify_math()}
    if args.with_official:
        beer, x, y, _, _ = load()
        for fold in partitions():
            positions(beer, fold)
        masks, products, rows = verify_budgets(beer, x)
        result.update(independent_beers=len(x), chemical_fields=x.shape[1], sensory_fields=y.shape[1],
                      folds=len(partitions()), budget_masks=masks, budget_products=products, budget_rows=rows)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

