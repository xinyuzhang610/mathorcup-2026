"""Exact normalisation over 32 joint panel states, with shrunk sensory couplings."""
from itertools import combinations,product
import argparse

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, RISK_FIELDS, THRESH, SCENARIOS, code, csv_save, load, mask_set, partitions, positions
from models import RankChemistry

STATES=np.array(list(product((0.,1.),repeat=5)))
PAIRS=list(combinations(range(5),2))
EDGE=np.stack([STATES[:,i]*STATES[:,j] for i,j in PAIRS],axis=1)
OWN=("DMS","X2.3.butanedione","X4VG","X.E..2.nonenal",None)
CONTEXT=("ethanol..v.v.","pH","glycerol","bitterness","ethyl_acetate","isobutanol","isoamyl_alcohol",
         "acetaldehyde","phenylacetaldehyde","furfural","GFS","CO2.PSI.")

def state_probs(d):
    pan=pd.read_csv(ROOT/"inputs/evidence/zenodo_v5_raw_sensory.csv",encoding="latin1")
    soft=[];hard=[]
    for beer in d.x.index:
        v=pan.loc[pan.beer_name==beer,list(RISK_FIELDS)].to_numpy(float)
        rng=np.random.default_rng(4409+int(beer))
        means=v[rng.integers(len(v),size=(800,len(v)))].mean(axis=1)
        probs=[];labels=[]
        for cut in THRESH:
            states=(means>cut)@(2**np.arange(4,-1,-1))
            probs.append(np.bincount(states,minlength=32)/len(means))
            labels.append(np.eye(32)[int((v.mean(0)>cut)@(2**np.arange(4,-1,-1)))])
        soft.append(probs);hard.append(labels)
    return np.stack(soft),np.stack(hard)

class DefectLaw:
    def __init__(self,x,fields,soft,hard):
        self.chem=RankChemistry(x)
        z=self.chem.encode(x)
        self.pc=PCA(n_components=7,whiten=True).fit(z)
        self.cols=[fields.index(k) for k in (*OWN[:-1],*CONTEXT) if k in fields]
        self.own_index=[self.cols.index(fields.index(k)) if k in fields and fields.index(k) in self.cols else None for k in OWN]
        Z=self.encode(x)
        self.prior=1-hard.mean(axis=0)[:,0]
        self.fitinfo={}
        for route,coupled,amount in (("independent",False,0.),("joint_hard",True,0.),("joint_soft",True,.55)):
            fitted=[]
            for j in range(len(THRESH)):
                target=(1-amount)*hard[:,j]+amount*soft[:,j]
                n,p=Z.shape
                penalty=np.ones((p,5))*.19
                penalty[0]=.002
                for k,col in enumerate(self.own_index):
                    if col is not None:
                        penalty[1+col,k]=.045
                def objective(w):
                    B=w[:p*5].reshape(p,5)
                    J=w[p*5:]
                    logits=(Z@B)@STATES.T
                    if coupled:logits+=J@EDGE.T
                    norm=logsumexp(logits,axis=1)
                    diff=(np.exp(logits-norm[:,None])-target)/n
                    gradB=Z.T@(diff@STATES)+penalty*B
                    gradJ=diff.sum(0)@EDGE+.13*J if coupled else np.empty(0)
                    val=np.mean(norm-(target*logits).sum(1))+.5*np.sum(penalty*B**2)+.065*(J@J)
                    return val,np.r_[gradB.ravel(),gradJ]
                init=np.zeros(p*5+(len(PAIRS) if coupled else 0))
                fit=minimize(objective,init,jac=True,method="L-BFGS-B",options={"maxiter":140,"ftol":1e-9})
                if not fit.success:raise RuntimeError(fit.message)
                fitted.append((fit.x[:p*5].reshape(p,5),fit.x[p*5:]))
            self.fitinfo[route]=fitted

    def encode(self,x):
        z=self.chem.encode(x)
        return np.column_stack([np.ones(len(z)),z[:,self.cols],self.pc.transform(z),
                                (~np.isfinite(x[:,self.cols[:4]])).astype(float)])

    def predict(self,x):
        Z=self.encode(x);routes={}; margins={}
        for route,fits in self.fitinfo.items():
            probs=[];marg=[]
            for B,J in fits:
                log=(Z@B)@STATES.T
                if len(J): log+=J@EDGE.T
                table=np.exp(log-logsumexp(log,axis=1,keepdims=True))
                probs.append(1-table[:,0]);marg.append(table@STATES)
            routes[route]=np.stack(probs,axis=1)
            margins[route]=np.stack(marg,axis=1)
        routes["guarded"]=.50*routes["joint_soft"]+.50*self.prior
        return routes,margins

def run(release):
    d,X,Y,C,V=load()
    soft,hard=state_probs(d)
    fields=d.x.columns.tolist();group=d.meta.origin.fillna("unknown").to_numpy()
    rows=[];atoms=[]
    if release:
        ids=joblib.load(ROOT/"models/release.joblib")["ids"]["dev"]
        idx=d.x.index.get_indexer(ids)
        model=DefectLaw(X[idx],fields,soft[idx],hard[idx])
        joblib.dump(model,ROOT/"models/defects.joblib",compress=3)
        return
    for f in partitions():
        g=positions(d,f);i,t=g["dev"],g["test"]
        model=DefectLaw(X[i],fields,soft[i],hard[i])
        masks=mask_set(X,t,i,group,f["seed"]+80)
        for m,r in SCENARIOS:
            probs,marg=model.predict(masks[m,r])
            for route,p in probs.items():
                for k,th in enumerate(THRESH):
                    h=pd.DataFrame({"repeat":f["repeat"],"fold":f["fold"],"beer":d.x.index[t],"mechanism":m,
                                    "rate":r,"threshold":th,"route":route,"risk":p[:,k],"event":V[t]>th})
                    rows.append(h)
            p=marg["joint_soft"][:,1,:]
            rows0=pd.DataFrame(p,columns=RISK_FIELDS)
            rows0["frechet_lo"]=p.max(1);rows0["frechet_hi"]=p.sum(1).clip(max=1.)
            rows0["independent_union"]=1-(1-p).prod(1)
            rows0["joint_union"]=probs["joint_soft"][:,1];rows0["beer"]=d.x.index[t].to_numpy()
            for k,vv in (("mechanism",m),("rate",r),("repeat",f["repeat"]),("fold",f["fold"])):rows0[k]=vv
            assert (rows0.joint_union>=rows0.frechet_lo-1e-8).all() and (rows0.joint_union<=rows0.frechet_hi+1e-8).all()
            atoms.append(rows0)
    csv_save(pd.concat(rows,ignore_index=True),OUT/"defects_products.csv")
    csv_save(pd.concat(atoms,ignore_index=True),OUT/"defects_margins.csv")
    print("completed",len(rows),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--release",action="store_true")
    from defects import run as run_persistable
    with threadpool_limits(limits=2):run_persistable(ap.parse_args().release)
