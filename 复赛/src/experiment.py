"""Paired evaluation, independent calibration, and the fitted local inference contract."""
import argparse
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from common import (ROOT, OUT, RISK_FIELDS, SCENARIOS, THRESH, code, csv_save, export_data, json_save,
                    load, mask_set, order_q, partitions, positions)
from models import DecisionLaw

TASKS=("style","sensory","risk")

def soft_labels(d):
    panel=pd.read_csv(ROOT/"inputs/evidence/zenodo_v5_raw_sensory.csv", encoding="latin1")
    prob=[]
    for b in d.x.index:
        vals=panel.loc[panel.beer_name.eq(b),list(RISK_FIELDS)].to_numpy()
        rng=np.random.default_rng(45820+int(b))
        sev=vals[rng.integers(len(vals),size=(1200,len(vals)))].mean(1).max(1)
        prob.append((sev[:,None]>THRESH).mean(0))
    return np.array(prob)

def choose(predicts, y, c, severity):
    losses=[]
    for r, pred in predicts.items():
        for task in TASKS:
            for route, v in pred[task].items():
                if task=="style":
                    f=f1_score(c,v.argmax(1),labels=np.unique(c),average="macro",zero_division=0)
                    loss=1-f-.015*np.log(v[np.arange(len(c)),c].clip(1e-8)).mean()
                elif task=="sensory":
                    loss=np.abs(y-v).mean()
                else:
                    loss=np.mean(((severity>1)-v[:,1])**2)
                losses.append({"rate":r,"task":task,"route":route,"loss":loss})
    table=pd.DataFrame(losses)
    avg=table.groupby(["task","route"]).loss.mean()
    return {t:avg.loc[t].idxmin() for t in TASKS},table

def fold_model(d,X,Y,C,soft,g,seed):
    groups=d.meta.origin.fillna("unknown").to_numpy()
    risk_idx=[d.y.columns.get_loc(f) for f in RISK_FIELDS]
    def fit(idx):
        return DecisionLaw(X[idx],Y[idx],C[idx],soft[idx],groups,risk_idx,d.rules,seed)
    warm=fit(g["fit"])
    inner=mask_set(X,g["validation"],g["fit"],groups,seed+200)
    select={r:warm.predict(v) for (m,r),v in inner.items() if m=="mcar"}
    val=g["validation"]
    choices, losses=choose(select,Y[val],C[val],Y[val][:,risk_idx].max(1))
    model=fit(g["dev"])
    anchors=KMeans(n_clusters=7,n_init=5,random_state=seed).fit(model.residual/model.spread).cluster_centers_
    dec=risk_idx+[d.y.columns.get_loc(f) for f in ("body","aftertaste")]
    return model,choices,losses,anchors,np.array(dec)

def calibrate(model, pred, y, choice, anchors, decision):
    point=pred["sensory"][choice["sensory"]]
    lo,hi=pred["lo_shape"],pred["hi_shape"]
    s=model.interval_scale
    scaled=(y-point)/model.spread
    proto=np.abs(scaled[:,None,:]-anchors[None,:,:]).max(-1).min(1)
    upper=np.maximum(point+.12,np.quantile(model.y,.92,axis=0)+.6*(point-model.y.mean(0)))
    residual=np.maximum((lo-y)/s,(y-hi)/s)
    upper_score=((y-upper)/s).max(1)
    # 80% training-conditional confidence that population coverage reaches 90%.
    tolerance_k=int(binom.ppf(.80,len(y),.90))+1
    tolerance=(np.inf if tolerance_k>len(y) else np.sort(upper_score)[tolerance_k-1])
    return {"symmetric":order_q(abs(scaled).max(1)), "conditional":order_q(residual.max(1)),
            "upper":max(0,order_q(upper_score)), "tolerance_upper":max(0,tolerance),
            "decision7":order_q(residual[:,decision].max(1)), "union7":order_q(proto),
            "marginal":np.array([order_q(residual[:,j]) for j in range(y.shape[1])])}

def endpoints(model, pred, choice, anchors, dec, cal):
    p=pred["sensory"][choice["sensory"]]
    lo,hi=pred["lo_shape"],pred["hi_shape"]
    s=model.interval_scale
    upper=np.maximum(p+.12,np.quantile(model.y,.92,axis=0)+.6*(p-model.y.mean(0)))
    q=cal["union7"]
    region=(p+(anchors.min(0)-q)*model.spread,p+(anchors.max(0)+q)*model.spread)
    pairs={"symmetric":(p-cal["symmetric"]*model.spread,p+cal["symmetric"]*model.spread),
           "conditional":(lo-cal["conditional"]*s,hi+cal["conditional"]*s),
           "upper":(np.zeros_like(p),upper+cal["upper"]*s),
           "tolerance_upper":(np.zeros_like(p),upper+cal["tolerance_upper"]*s),
           "marginal":(lo-cal["marginal"]*s,hi+cal["marginal"]*s),
           "decision7":(lo[:,dec]-cal["decision7"]*s[dec],hi[:,dec]+cal["decision7"]*s[dec]),
           "union7":region}
    return {k:(a.clip(0,6),b.clip(0,6)) for k,(a,b) in pairs.items()}

def fit_one(d,X,Y,C,V,soft,f,out,weight=False, release=False):
    out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    g=positions(d,f) if not release else f["positions"]
    seed=f["seed"]; name=code(f)
    model,choices,inner,anchors,dec=fold_model(d,X,Y,C,soft,g,seed)
    groups=d.meta.origin.fillna("unknown").to_numpy()
    calmask=mask_set(X,g["calibration"],g["dev"],groups,seed+70)
    if not release:
        testmask=mask_set(X,g["test"],g["dev"],groups,seed+80)
    rows=[]; arrays={}; bank={}
    for idx,(m,r) in enumerate(SCENARIOS):
        cp=model.predict(calmask[m,r])
        cal=calibrate(model,cp,Y[g["calibration"]],choices,anchors,dec)
        bank[(m,r)]=cal
        if release:
            continue
        t=g["test"]; forecast=model.predict(testmask[m,r])
        base={"repeat":f["repeat"],"fold":f["fold"],"beer":d.x.index[t],"mechanism":m,"rate":r,
              "scenario":idx,"style_true":C[t],"event":V[t]>1.,"visible":np.isfinite(testmask[m,r]).sum(1)}
        storage={"beer":d.x.index[t].to_numpy(),"truth":Y[t],"style":C[t],"severity":V[t]}
        for task in TASKS:
            candidates=forecast[task]|{"selected":forecast[task][choices[task]]}
            for tag,v in candidates.items():
                detail={}
                if task=="style":
                    detail={"guess":v.argmax(1),"p_true":v[np.arange(len(t)),C[t]],"confidence":v.max(1)}
                elif task=="sensory":
                    detail={"mae":np.abs(Y[t]-v).mean(1)}
                else:
                    detail={"risk":v[:,1],"brier":((V[t]>1.)-v[:,1])**2}
                rows.append(pd.DataFrame(base|{"task":task,"route":tag}|detail))
                storage[task+"_"+tag]=v.astype("float32")
        for tag,(low,high) in endpoints(model,forecast,choices,anchors,dec,cal).items():
            truth=Y[t][:,dec] if tag=="decision7" else Y[t]
            inside=(truth>=low-1e-9)&(truth<=high+1e-9)
            exact=inside.all(1)
            if tag=="union7":
                z=(Y[t]-forecast["sensory"][choices["sensory"]])/model.spread
                exact=np.abs(z[:,None,:]-anchors[None,:,:]).max(-1).min(1)<=cal["union7"]+1e-9
            rows.append(pd.DataFrame(base|{"task":"interval","route":tag,"width":(high-low).mean(1),
                                       "coverage":inside.all(1),"marginal":inside.mean(1),"region":exact}))
            storage["lo_"+tag]=low.astype("float32")
            storage["hi_"+tag]=high.astype("float32")
        for k,val in storage.items():
            arrays.setdefault(k,[]).append(val)
    if not release:
        csv_save(pd.concat(rows,ignore_index=True),out/(name+".csv"))
        np.savez_compressed(out/(name+".npz"),**{k:np.stack(v) for k,v in arrays.items()})
    csv_save(inner,out/(name+"_inner.csv"))
    json_save(out/(name+".json"),{"fold":name,"choice":choices,"seconds":round(perf_counter()-start,3),
                                 "ids":{k:d.x.index[v].tolist() for k,v in g.items()}})
    if weight or release:
        bundle={"model":model,"choices":choices,"anchors":anchors,"decision":dec,"cal":bank,
                "fields":d.x.columns.tolist(),"sensory":d.y.columns.tolist(),"classes":d.class_names,
                "hashes":d.provenance,"ids":{k:d.x.index[v].tolist() for k,v in g.items()}}
        joblib.dump(bundle,out/("release.joblib" if release else name+".joblib"),compress=3)
    print(name,choices,round(perf_counter()-start,1),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--folds",default="all"); ap.add_argument("--out",default=str(OUT/"paired"))
    ap.add_argument("--release",action="store_true")
    args=ap.parse_args()
    d,X,Y,C,V=load()
    export_data(d)
    soft=soft_labels(d)
    if args.release:
        from v1src.warning import reserve
        dev,cal=reserve(np.arange(len(d.x)),C,62832,.24)
        it,va=reserve(dev,C,67905,.24)
        g={"dev":dev,"fit":it,"validation":va,"calibration":cal}
        return fit_one(d,X,Y,C,V,soft,{"seed":82970,"repeat":4,"fold":0,"positions":g},ROOT/"models",release=True)
    from pathlib import Path
    for j,f in enumerate(partitions()):
        if args.folds=="all" or j in map(int,args.folds.split(",")):
            fit_one(d,X,Y,C,V,soft,f,Path(args.out),weight=(j==0))

if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
