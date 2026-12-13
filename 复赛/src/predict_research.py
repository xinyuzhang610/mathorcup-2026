"""Load the V4 demonstration fold and expose both 40D region scores."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import ROOT, SCENARIOS, csv_save, json_save
from calibration import calibrated
from research import scenario_scores

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mask",default="mcar")
    parser.add_argument("--rate",type=float,default=0.)
    parser.add_argument("--style",choices=("v3_head","selected","neighbours","multiscale","conditional_fusion"),default="selected")
    parser.add_argument("--risk",choices=("v3_calibrated","hard_kernel","uniform_soft","exchangeable_panel"),default="exchangeable_panel")
    a=parser.parse_args()
    case=(a.mask,a.rate)
    if case not in SCENARIOS:
        parser.error("请选择实验口径中的缺测场景。")
    pack=joblib.load(ROOT/"models/v4_r0_f0.joblib")
    frame=pd.read_csv(a.input)
    x=frame.reindex(columns=pack["fields"]).apply(pd.to_numeric,errors="raise").to_numpy(float)
    if not len(x) or np.isinf(x).any() or not np.isfinite(x).any(axis=1).all():
        raise ValueError("输入每行至少需要一个有限的官方量尺化学测量值。")
    model=pack["local"].model
    region=pack["region"]
    p, styles, distance, risks, scale=scenario_scores(model,pack["local"],pack["risk"],region,x,model.predict(x),pack["reference_choice"])
    style_route=pack["choices"][a.rate] if a.style=="selected" else a.style
    style=styles[style_route]
    risk=np.minimum.accumulate(calibrated(risks[a.risk],pack["risk_calibration"][case+(a.risk,)]),axis=1)
    q=pack["q"][case+("intersection",)]
    lo,hi=region.width(p,scale,np.full(len(x),q))
    ids=frame["beer"] if "beer" in frame else np.arange(1,len(x)+1)
    a.out.mkdir(parents=True,exist_ok=True)
    output=pd.DataFrame({"beer_or_input_row":ids,"style":np.asarray(pack["classes"])[style.argmax(1)],
                         "panel_any_gt_0.5":risk[:,0],"panel_any_gt_1":risk[:,1],"panel_any_gt_1.5":risk[:,2],
                         "region_q":q,"distance_neighbourhood":distance,"region_scale":scale})
    csv_save(output,a.out/"predictions.csv")
    csv_save(pd.DataFrame({"beer_or_input_row":np.repeat(ids,40),"attribute":np.tile(pack["attributes"],len(x)),
                           "central_score":p.ravel(),"lower_projection":lo.ravel(),"upper_projection":hi.ravel()}),a.out/"sensory.csv")
    precision=region.factor
    from scipy.linalg import cho_solve
    inverse=cho_solve(precision,np.eye(40))
    np.savez_compressed(a.out/"region_parameters.npz",point=p,scale=scale,sd=region.sd,precision=inverse,
                        r_box=region.r_box,r_ell=region.r_ell,q=q)
    json_save(a.out/"conditions.json",{"style_route":style_route,"risk_route":a.risk,"mask_case":list(case),
               "model_fold":"r0_f0","risk_target":"any of five tasting-panel average scores strictly exceeds the stated threshold",
               "region_membership":"max(max(abs(z))/r_box, sqrt(z.T @ precision @ z)/r_ell) <= q, z=(y-point)/(SD*scale)"})

if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
