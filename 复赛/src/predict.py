"""Predict from a CSV with official-scale chemical columns; no predictions leave this process."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import ROOT,SCENARIOS,THRESH,csv_save,json_save
from experiment import endpoints

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--rate",type=float,choices=(0.,.3,.5,.7),default=0.)
    ap.add_argument("--mechanism",choices=("mcar","by_origin","mnar_low"),default="mcar")
    ap.add_argument("--style-head",choices=("selected","hybrid"),default="selected")
    ap.add_argument("--risk-head",choices=("selected","risk_pool","structured","calibrated"),default="calibrated")
    ap.add_argument("--interval",choices=("conditional","tolerance_upper","symmetric"),default="tolerance_upper")
    a=ap.parse_args();raw=pd.read_csv(a.input)
    pack=joblib.load(ROOT/"models/release.joblib")
    fields=pack["fields"]
    if raw.empty or not set(fields).intersection(raw.columns):raise ValueError("No recognised official-scale measurements")
    x=raw.reindex(columns=fields).apply(pd.to_numeric,errors="raise").to_numpy(float)
    if np.isinf(x).any() or (~np.isfinite(x)).all(1).any():raise ValueError("A row has no finite measurement or has infinity")
    case=(a.mechanism,a.rate) if a.rate else ("mcar",0.)
    model=pack["model"];selected=pack["choices"]
    forecast=model.predict(x)
    style=forecast["style"][selected["style"]]
    if a.style_head=="hybrid":
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
        from frontier import Foundation
        from hybrid import fusion
        from common import load
        d,X,Y,C,V=load();dev=d.x.index.get_indexer(pack["ids"]["dev"])
        base=Foundation(X[dev],Y[dev],C[dev],V[dev]>1,82970,"icl_recover")
        style=fusion(style,base.predict(x)[0],a.rate)
    scores=forecast["sensory"][selected["sensory"]]
    if a.risk_head=="structured":
        risk=joblib.load(ROOT/"models/defects.joblib").predict(x)[0]["guarded"]
    elif a.risk_head=="calibrated":
        from calibration import calibrated
        parms=joblib.load(ROOT/"models/risk_calibration.joblib")[case]
        risk=calibrated(forecast["risk"]["risk_pool"],parms)
    else:
        risk=forecast["risk"][selected["risk"] if a.risk_head=="selected" else "risk_pool"]
    # Each underlying model scores all three thresholds. Project only if a crossing occurs.
    risk=np.minimum.accumulate(risk,axis=1)
    lo,hi=endpoints(model,forecast,selected,pack["anchors"],pack["decision"],pack["cal"][case])[a.interval]
    ids=raw["beer"].to_numpy() if "beer" in raw else np.arange(1,len(raw)+1)
    frame=pd.DataFrame({"beer_or_input_row":ids,"style":np.array(pack["classes"])[style.argmax(1)],
                        "total_missing":(~np.isfinite(x)).mean(1),"n_measured":np.isfinite(x).sum(1)})
    for j,th in enumerate(THRESH):frame[f"panel_any_gt_{th:g}"]=risk[:,j]
    a.out.mkdir(parents=True,exist_ok=True)
    csv_save(pd.concat([frame,pd.DataFrame(style,columns=["style_score_"+n for n in pack["classes"]])],axis=1),a.out/"style_risk.csv")
    csv_save(pd.DataFrame({"beer_or_input_row":np.repeat(ids,40),"attribute":np.tile(pack["sensory"],len(ids)),
                           "point":scores.ravel(),"joint_lower":lo.ravel(),"joint_upper":hi.ravel()}),a.out/"sensory.csv")
    json_save(a.out/"conditions.json",{"style":a.style_head,"risk":a.risk_head,"interval":a.interval,"mask_calibration":list(case),
                "nominal_joint":.90,"model_choices":selected,"risk_event":"any of five product-level tasting means above threshold",
                "deployment":"within-study research; new batches and real defects unvalidated"})

if __name__=="__main__":
    with threadpool_limits(limits=2):run()
