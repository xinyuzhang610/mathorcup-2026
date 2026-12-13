"""Compare multi-output kernel shrinkage with and without cross-task transfer."""

import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from experiment import SCENARIOS, positions, product_arrays
from v1src.data import PROJECT, csv_save, load_data, rule_project
from v1src.models import MECHANISMS, make_masks, masked, scale_from_train
from v2models import FactorChemistry, mean_kernel, scaled_class_signal, sensory_signal


def task_covariance(standardized, groups, mode):
    corr = standardized.T @ standardized / len(standardized)
    if mode == "independent":
        active = np.zeros_like(corr)
    elif mode == "within_task":
        active = np.where(groups[:, None] == groups[None, :], corr, 0.)
    elif mode == "cross_task":
        active = corr
    elif mode == "cross_without_risk":
        active = np.where(
            ((groups[:, None] != 2) & (groups[None, :] != 2)) |
            ((groups[:, None] == 2) & (groups[None, :] == 2)), corr, 0.)
    else:
        raise ValueError(mode)
    return .72 * np.eye(len(corr)) + .28 * active


def main():
    root = PROJECT / "results"
    parts = json.loads((root / "partitions.json").read_text("utf-8"))
    data = load_data()
    X, S, Y, severity, origin = product_arrays(data)
    nstyle = len(data.class_names)
    nsensory = Y.shape[1]
    groups = np.repeat(np.arange(3), [nstyle, nsensory, 1])
    outputs = np.column_stack([np.eye(nstyle)[S], Y, severity > 1.])
    modes = ("independent", "within_task", "cross_without_risk", "cross_task")
    records = []
    for fold in parts:
        indices = positions(data, fold)
        dev, test = indices["dev"], indices["test"]
        chemistry = FactorChemistry(X[dev])
        train = chemistry.posterior(X[dev])
        weight = .55 * scaled_class_signal(train[0], S[dev], nstyle)
        weight += .45 * sensory_signal(train[0], Y[dev])
        gram = mean_kernel(train, train, weight)
        eigenvalues, basis = np.linalg.eigh(gram)
        center = outputs[dev].mean(axis=0)
        scale = outputs[dev].std(axis=0).clip(.15, None)
        standardized = (outputs[dev] - center) / scale
        offsets = {}
        # Solve K A + lambda A B^-1 = T in the two spectral bases.
        for mode in modes:
            b, tasks = np.linalg.eigh(task_covariance(standardized, groups, mode))
            adjusted = eigenvalues.clip(0)[:, None] + .64 / b[None, :]
            coefficients = (basis.T @ standardized @ tasks) / adjusted
            offsets[mode] = basis @ coefficients @ tasks.T
        median, width, _, _ = scale_from_train(X[dev])
        masks = {
            m: make_masks(X[test], origin, m, fold["seed"]+80+k, median, width)
            for k, m in enumerate(MECHANISMS)
        }
        for mechanism, rate in SCENARIOS:
            cloud = chemistry.posterior(masked(X[test], masks[mechanism][rate]))
            cross = mean_kernel(cloud, train, weight)
            for mode in modes:
                response = (cross @ offsets[mode]) * scale + center
                style = softmax(response[:, :nstyle] / .23, axis=1)
                scores = rule_project(response[:, nstyle:-1], data.rules)
                probability = response[:, -1].clip(.01, .99)
                records.append(pd.DataFrame({
                    "beer": data.x.index[test], "repeat": fold["repeat"], "fold": fold["fold"],
                    "mechanism": mechanism, "rate": rate, "mode": mode,
                    "class": S[test], "guess": style.argmax(axis=1),
                    "mae": np.abs(scores - Y[test]).mean(axis=1),
                    "proxy_probability": probability, "proxy_truth": severity[test] > 1.,
                    "brier": (probability - (severity[test] > 1.))**2,
                }))
        print(f"transfer r{fold['repeat']}_f{fold['fold']}", flush=True)
    detail = pd.concat(records, ignore_index=True)
    csv_save(detail, root / "task_transfer_by_product.csv")
    summary = []
    for part, table in (("paired", detail[detail.repeat < 3]), ("alternate", detail[detail.repeat == 3])):
        for (m, r, mode), g in table.groupby(["mechanism", "rate", "mode"]):
            summary.append({
                "partition": part, "mechanism": m, "rate": r, "mode": mode,
                "macro_f1": f1_score(g["class"], g.guess, average="macro", zero_division=0),
                "mae": g.mae.mean(), "brier": g.brier.mean(), "beers": g.beer.nunique(),
            })
    csv_save(pd.DataFrame(summary), root / "task_transfer_metrics.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
