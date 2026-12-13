"""Shrinkage calibration for the locked residual/kernel risk pool."""
import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from common import ROOT,OUT,SCENARIOS,THRESH,code,csv_save,load,mask_set,partitions,positions
from experiment import fold_model,soft_labels

def fit_calibration(p,y,prior):
    pars=[]
    for k in range(len(THRESH)):
        center=logit(np.clip(prior[k],.015,.985));u=logit(np.clip(p[:,k],.005,.995))-center
        target=(y>THRESH[k]).astype(float)
        def objective(a):
            z=center+a[0]+a[1]*u
            value=(np.logaddexp(0,z)-target*z).sum()+2*a[0]**2+3*(a[1]-.65)**2
            res=expit(z)-target
            return value,np.array([res.sum()+4*a[0],u@res+6*(a[1]-.65)])
        fit=minimize(objective,[0.,.65],jac=True,method="L-BFGS-B",bounds=[(-2,2),(0,3)])
        pars.append([center,*fit.x])
    return np.asarray(pars)

def calibrated(p,params):
    c,a,b=params.T
    adjusted=expit(c+a+b*(logit(p.clip(.005,.995))-c))
    return np.minimum.accumulate(adjusted,axis=1)

def run(release=False):
    d,X,Y,C,V=load();groups=d.meta.origin.fillna("unknown").to_numpy();soft=soft_labels(d)
    products=[];coef=[]
    if release:
        pack=joblib.load(ROOT/"models/release.joblib")
        g={k:d.x.index.get_indexer(ids) for k,ids in pack["ids"].items()}
        cases=[({"repeat":4,"fold":0,"seed":82970},g,pack["model"])]
    else:
        cases=[(f,positions(d,f),None) for f in partitions()]
    for f,g,model in cases:
        if model is None:model=fold_model(d,X,Y,C,soft,g,f["seed"])[0]
        cal=mask_set(X,g["calibration"],g["dev"],groups,f["seed"]+70)
        if not release:test=mask_set(X,g["test"],g["dev"],groups,f["seed"]+80)
        calibrators={}
        for m,r in SCENARIOS:
            risk=model.predict(cal[m,r])["risk"]["risk_pool"]
            params=fit_calibration(risk,V[g["calibration"]],model.prior)
            calibrators[(m,r)]=params
            for j,th in enumerate(THRESH):
                coef.append({"repeat":f["repeat"],"fold":f["fold"],"mechanism":m,"rate":r,"threshold":th,
                             "prior_logit":params[j,0],"intercept":params[j,1],"slope":params[j,2]})
            if release:continue
            t=g["test"];p=calibrated(model.predict(test[m,r])["risk"]["risk_pool"],params)
            for k,th in enumerate(THRESH):
                products.append(pd.DataFrame({"repeat":f["repeat"],"fold":f["fold"],"mechanism":m,"rate":r,
                                  "threshold":th,"beer":d.x.index[t],"event":V[t]>th,"risk":p[:,k],"route":"calibrated_pool"}))
        if release:
            joblib.dump(calibrators,ROOT/"models/risk_calibration.joblib")
            return
    df=pd.concat(products,ignore_index=True);csv_save(df,OUT/"calibrated_products.csv")
    csv_save(pd.DataFrame(coef),OUT/"calibration_slopes.csv")
    from analyze import summaries
    csv_save(summaries(df,["mechanism","rate","route","threshold"]),OUT/"calibrated_metrics.csv")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--release",action="store_true")
    with threadpool_limits(limits=2):run(ap.parse_args().release)
