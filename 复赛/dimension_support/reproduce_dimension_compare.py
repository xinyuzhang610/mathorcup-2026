"""Reproduction of the 2026-12-08 exploratory V3 40/50 target comparison.
AI-assisted code (ChatGPT); run with the original V3 package, not standalone.
Does not modify model source, existing model outputs or the manuscript.
"""
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd

if len(sys.argv) != 2:
    raise SystemExit('Usage: python reproduce_dimension_compare.py <V3 project root>')
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from common import load, partitions, positions, mask_set, ROOT
from experiment import fold_model, soft_labels, calibrate, endpoints

d, X, Y, C, V = load()
all_y = d.all_scores
card = pd.read_csv(ROOT / 'inputs/evidence/CARD_FIELD_MAP.csv')
pc = card.set_index('card_output_cell')['official_attachment4_target'].to_dict()
rules = tuple((all_y.columns.get_loc(pc.get(r.parent_group_score_cell)),
               all_y.columns.get_loc(r.official_attachment4_target))
              for r in card.itertuples()
              if pc.get(r.parent_group_score_cell) in all_y.columns
              and r.official_attachment4_target in all_y.columns)
assert Y.shape == (250, 40) and all_y.shape == (250, 50)
d50 = replace(d, y=all_y, rules=rules)
idx = all_y.columns.get_indexer(d.y.columns)
extra = np.flatnonzero(~all_y.columns.isin(d.y.columns))
soft = soft_labels(d)
groups = d.meta.origin.fillna('unknown').to_numpy()
rows = []
for f in partitions()[:3]:
    g = positions(d, f)
    seed, t, c = f['seed'], g['test'], g['calibration']
    cm = mask_set(X, c, g['dev'], groups, seed + 70)
    tm = mask_set(X, t, g['dev'], groups, seed + 80)
    for dd, YY in [(d, Y), (d50, all_y.to_numpy())]:
        m, ch, _, anc, dec = fold_model(dd, X, YY, C, soft, g, seed)
        for rate in (0., .7):
            cp, fp = m.predict(cm['mcar', rate]), m.predict(tm['mcar', rate])
            cal = calibrate(m, cp, YY[c], ch, anc, dec)
            lo, hi = endpoints(m, fp, ch, anc, dec, cal)['tolerance_upper']
            err = abs(YY[t] - fp['sensory'][ch['sensory']])
            inside = (YY[t] >= lo - 1e-9) & (YY[t] <= hi + 1e-9)
            is50 = YY.shape[1] == 50
            rows.append(dict(fold=f['fold'], dim=YY.shape[1], rate=rate, n=len(t),
                             common_mae=err[:, idx].mean() if is50 else err.mean(),
                             all_mae=err.mean(), extra_mae=err[:, extra].mean() if is50 else np.nan,
                             coverage=inside.all(1).mean(), width=(hi-lo).mean()))
        print('FOLD', f['fold'], YY.shape[1], pd.DataFrame(rows[-2:]).round(5).to_string(index=False), flush=True)
print('SUMMARY', pd.DataFrame(rows).groupby(['dim','rate']).mean(numeric_only=True).round(5).to_string(), flush=True)
