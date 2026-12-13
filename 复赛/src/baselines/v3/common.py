"""Shared data contract. A row is one beer, even when its panel has many tasters."""
import json
from pathlib import Path

import numpy as np

from v1src.data import RATES, RISK_FIELDS, csv_save, json_save, load_data, rule_project
from v1src.models import MECHANISMS, make_masks, masked, scale_from_train

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SCENARIOS = [(m,r) for m in MECHANISMS for r in RATES if m == "mcar" or r > 0]
THRESH = np.array([.5, 1., 1.5])

def load():
    d = load_data()
    X, Y = d.x.to_numpy(), d.y.to_numpy()
    C = np.searchsorted(d.class_names, d.style)
    Z = d.y.loc[:,list(RISK_FIELDS)].to_numpy().max(axis=1)
    return d, X, Y, C, Z

def partitions():
    return json.loads((ROOT/"reference/v2/partitions.json").read_text("utf-8"))

def positions(d,f):
    idx = {int(b):i for i,b in enumerate(d.x.index)}
    g = {k:np.array([idx[b] for b in f[k+"_beers"]]) for k in ("dev","fit","validation","calibration","test")}
    roles = [set(g[k]) for k in ("fit","validation","calibration","test")]
    assert sum(map(len,roles)) == len(set.union(*roles)) == len(d.x)
    assert set(g["dev"]) == roles[0]|roles[1]
    return g

def mask_set(X, idx, train, groups, seed):
    mid, scale, _, _ = scale_from_train(X[train])
    output = {}
    for j, m in enumerate(MECHANISMS):
        masks = make_masks(X[idx], groups, m, seed+j, mid, scale)
        for r in RATES:
            if (m,r) in SCENARIOS:
                output[m,r] = masked(X[idx], masks[r])
    return output

def order_q(scores, level=.9):
    scores = np.sort(scores)
    k = int(np.ceil((len(scores)+1)*level))
    return scores[k-1] if k <= len(scores) else np.inf

def code(f):
    return f"r{f['repeat']}_f{f['fold']}"

def export_data(d):
    json_save(OUT/"schema.json", {"fields":d.x.columns.tolist(),"classes":d.class_names,"sensory":d.y.columns.tolist(),
                                    "rules":list(d.rules),"risk_fields":list(RISK_FIELDS),"thresholds":THRESH.tolist()})
