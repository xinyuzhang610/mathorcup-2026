"""Draw-ready TreeSHAP statistics from models fitted inside the frozen beer partitions."""
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBRegressor

from prepare import CHEM, load
from common import partitions, positions

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TARGETS = {"body": "酒体", "aftertaste": "余味"}
MODEL = dict(n_estimators=140, max_depth=3, learning_rate=.055, min_child_weight=6,
             reg_lambda=3., subsample=.85, colsample_bytree=.90, n_jobs=3,
             objective="reg:squarederror", tree_method="hist")

def heldout_explanations(d, X, target):
    samples = []
    for fold in partitions():
        if fold["repeat"] >= 3:
            continue
        pos = positions(d, fold)
        train, test = pos["dev"], pos["test"]
        assert not set(train).intersection(test)
        y = d.y[target].to_numpy()
        model = XGBRegressor(**MODEL, random_state=fold["seed"]).fit(X[train], y[train])
        data = DMatrix(X[test], nthread=3)
        booster = model.get_booster()
        shap = booster.predict(data, pred_contribs=True)
        pair = booster.predict(data, pred_interactions=True)
        output = booster.predict(data, output_margin=True)
        np.testing.assert_allclose(pair, pair.transpose(0, 2, 1), atol=2e-5)
        np.testing.assert_allclose(pair.sum(axis=2), shap, atol=2e-5)
        np.testing.assert_allclose(pair.sum(axis=(1, 2)), output, atol=2e-5)
        samples.append(dict(beer=d.x.index.to_numpy()[test], repeat=np.full(len(test), fold["repeat"]),
                            fold=np.full(len(test), fold["fold"]), truth=y[test], prediction=output,
                            shap=shap, interaction=pair))
    data = {k: np.concatenate([row[k] for row in samples]) for k in samples[0]}
    count = pd.DataFrame({"beer": data["beer"], "repeat": data["repeat"]}).value_counts()
    assert len(count) == 750 and count.max() == 1 and len(set(data["beer"])) == 250
    return data

def main():
    d, *_ = load()
    X = d.x[list(CHEM)].to_numpy()
    labels = list(CHEM.values())
    rows, scores, evidence = [], [], {}
    n = len(labels)
    for endpoint, label in TARGETS.items():
        data = heldout_explanations(d, X, endpoint)
        for k, v in data.items():
            evidence[f"{endpoint}_{k}"] = v
        node = np.abs(data["shap"][:, :n]).mean(axis=0)
        phi = data["interaction"][:, :n, :n]
        # An undirected edge names an unordered pair. Each cell contributes half of that pair term.
        edge = 2 * np.abs(phi).mean(axis=0)
        signed = 2 * phi.mean(axis=0)
        for i, name in enumerate(labels):
            rows.append((label, "node", name, name, node[i], 0.))
        for i, left in enumerate(labels):
            for j in range(i + 1, n):
                rows.append((label, "edge", left, labels[j], edge[i, j], signed[i, j]))
        scores.append((label, len(data["beer"]), np.mean(np.abs(data["prediction"]-data["truth"]))))
    pd.DataFrame(rows, columns=["endpoint","kind","left","right","strength","signed_mean"]).to_csv(
        DATA/"shap_network.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(scores, columns=["endpoint","rows","mae"]).to_csv(DATA/"shap_scores.csv",index=False,encoding="utf-8-sig")
    np.savez_compressed(DATA/"shap_heldout.npz", features=np.array(list(CHEM)), **evidence)
    print(pd.DataFrame(scores, columns=["endpoint","rows","mae"]).to_string(index=False))

    mae = pd.read_csv(DATA/"waterfall.csv")
    names = {"body":"酒体", "aftertaste":"余味", "alcohol":"酒精感", "sweetness":"甜味",
             "bitternes":"苦味", "F_esters_all":"酯味", "F_hops_all":"酒花味", "co2":"碳酸感"}
    ordering = {d.y.columns.get_loc(k): (i, v) for i, (k, v) in enumerate(names.items())}
    q = mae[mae.target.isin(ordering) & mae.rate.isin([0., .7])].copy()
    q["order"] = q.target.map(lambda k: ordering[k][0])
    q["label"] = q.target.map(lambda k: ordering[k][1])
    assert q.shape[0] == 16 and set(q.rows) == {750}
    q.to_csv(DATA/"arc_comparison.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
