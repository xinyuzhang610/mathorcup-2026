"""Data, numerical, prediction, optional historical and single-fold replay checks."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from common import ROOT,OUT,SCENARIOS,code,load,mask_set,partitions,positions,json_save
from experiment import endpoints

def digest(p):
    with p.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def run(replay=False):
    d,X,Y,C,V=load();groups=d.meta.origin.fillna("unknown").to_numpy()
    old={}
    for tag,path in (("V1",ROOT.with_name("autonomous_solution")),("V2",ROOT.with_name("autonomous_solution_v2"))):
        if not path.is_dir():continue
        m=json.loads((path/"DELIVERY_MANIFEST.json").read_text("utf-8"))["deliverables"]
        assert all(digest(path/k)==v["sha256"] for k,v in m.items());old[tag]=len(m)
    protocol=digest(ROOT/"PROTOCOL.md");assert protocol.upper()==(ROOT/"evidence/protocol.sha256").read_text().strip()
    rows=0;stats=[]
    for f in partitions():
        ix=positions(d,f);t=ix["test"];groupset=mask_set(X,t,ix["dev"],groups,f["seed"]+80)
        key=code(f);tab=pd.read_csv(OUT/"paired"/(key+".csv")).query("route=='selected' and task=='style'")
        with np.load(OUT/"paired"/(key+".npz")) as z,np.load(ROOT/"reference/v2"/(key+".npz")) as ref:
            for j,(m,r) in enumerate(SCENARIOS):
                vv=tab[tab.mechanism.eq(m)&tab.rate.eq(r)].set_index("beer").loc[d.x.index[t]]
                np.testing.assert_array_equal(vv.visible,np.isfinite(groupset[m,r]).sum(1))
                sel=(ref["mechanism"]==m)&(ref["rate"]==r)
                np.testing.assert_array_equal(ref["beer"][sel],z["beer"][j])
                np.testing.assert_array_equal(ref["visible"][sel],vv.visible)
                np.testing.assert_allclose(z["truth"][j],Y[t],atol=3e-7)
                np.testing.assert_allclose(z["style_selected"][j].sum(1),1.,atol=5e-7)
                for a,b in d.rules:assert (z["sensory_selected"][j,:,a]>=z["sensory_selected"][j,:,b]-1e-6).all()
                for fld in ("conditional","symmetric","upper","decision7","tolerance_upper","union7"):
                    assert (z["lo_"+fld][j]<=z["hi_"+fld][j]+1e-6).all()
                stats.append(pd.DataFrame({"repeat":f["repeat"],"m":m,"r":r,"c":C[t],"p":z["style_selected"][j].argmax(1),
                        "err":np.abs(z["sensory_selected"][j]-Y[t]).mean(1),"brier":(z["risk_selected"][j,:,1]-(V[t]>1))**2}))
                rows+=len(t)
    assert rows==10000
    st=pd.concat(stats)
    report=pd.read_csv(OUT/"generations.csv").query("name=='V3'")
    for v in report.itertuples():
        q=st[st.repeat.lt(3) if v.partition=="paired" else st.repeat.eq(3)]
        q=q[q.m.eq(v.mechanism)&q.r.eq(v.rate)]
        np.testing.assert_allclose([f1_score(q.c,q.p,average="macro"),q.err.mean(),q.brier.mean()],[v.f1,v.mae,v.brier],atol=1e-6)
    scores=pd.read_csv(OUT/"defects_margins.csv")
    assert np.all((scores.joint_union>=scores.frechet_lo-1e-8)&(scores.joint_union<=scores.frechet_hi+1e-8))
    geo=joblib.load(OUT/"paired/r0_f0.joblib")["model"]; K=geo.K
    for j in (0,9,22,55):
        keep=np.arange(len(K))!=j
        A=cho_solve(cho_factor(K[keep][:,keep]+.58*np.eye(keep.sum())),np.eye(keep.sum()))
        a=A.sum(1); offset=a@geo.y[keep]/a.sum()
        forecast=offset+K[j,keep]@A@(geo.y[keep]-offset)
        np.testing.assert_allclose(geo.y[j]-forecast,geo.residual[j],atol=1e-8)
    with np.load(OUT/"budget_adaptive_masks.npz") as masks:
        for f in partitions():
            for b in (17,34,68,112):
                np.testing.assert_array_equal(np.unpackbits(masks[f"{code(f)}_b{b}"],axis=1,count=225).sum(1),b)
    pack=joblib.load(ROOT/"models/release.joblib"); demo=ROOT/"demo";demo.mkdir(exist_ok=True)
    mask=mask_set(X,np.arange(5),np.arange(10,100),groups,97)
    for name,rate,head,interval in [("full",0.,"structured","conditional"),("heavy",.7,"calibrated","tolerance_upper")]:
        x=mask["mcar",rate];data=pd.DataFrame(x,columns=d.x.columns,index=d.x.index[:5]).reset_index()
        path=demo/(name+"_input.csv");data.to_csv(path,index=False)
        dest=demo/name
        subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"predict.py"),str(path),"--out",str(dest),"--rate",str(rate),
                        "--risk-head",head,"--interval",interval],cwd=ROOT,check=True)
        preds=pd.read_csv(dest/"sensory.csv");sty=pd.read_csv(dest/"style_risk.csv")
        forecast=pack["model"].predict(x);yp=forecast["sensory"][pack["choices"]["sensory"]]
        np.testing.assert_allclose(yp,preds.point.to_numpy().reshape(5,40),atol=1e-6)
        np.testing.assert_allclose(sty.filter(like="style_score_").sum(1),1.,atol=1e-7)
        assert np.all(np.diff(sty.filter(like="panel_any_gt_").to_numpy(),axis=1)<=1e-8)
        assert ((preds.joint_lower>=0)&(preds.joint_lower<=preds.joint_upper)&(preds.joint_upper<=6)).all()
    replay_check=None
    if replay:
        with tempfile.TemporaryDirectory(prefix="beer_replay_") as td:
            subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"experiment.py"),"--folds","0","--out",td],cwd=ROOT,check=True)
            replay_check={}
            for ext in (".npz",".csv","_inner.csv"):
                name="r0_f0"+ext
                b=Path(td)/name;a=OUT/"paired"/name
                if ext==".npz":
                    with np.load(a) as h,np.load(b) as j:
                        assert set(h.files)==set(j.files)
                        for k in h.files:np.testing.assert_allclose(h[k],j[k],atol=1e-6,rtol=1e-6)
                else:pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),atol=1e-7,rtol=1e-7)
                replay_check[name]=digest(a)==digest(b)
    dest=OUT/("verification_replay.json" if replay else "verification.json")
    json_save(dest,{"historic_artifacts_verified":old,"products":len(d.x),"paired_and_alternate_folds":12,"selected_out_of_fold_rows":rows,
                    "score_dimensions":40,"style_classes":22,"original_mask_counts_equal":True,"local_metrics_recomputed":True,
                    "analytic_leave_one_out_matches_four_exact_refits":True,"union_bounds_checked":len(scores),"adaptive_budgets_verified":48,
                    "fresh_process_serving":["full","heavy"],"independent_refit_bytes_equal":replay_check})
    print(dest.read_text("utf-8"))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--replay",action="store_true")
    with threadpool_limits(limits=2):run(ap.parse_args().replay)
