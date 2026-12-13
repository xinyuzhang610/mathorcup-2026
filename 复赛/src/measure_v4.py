"""Conditional Gaussian mixture information by Gauss–Hermite, with V3's predictor held fixed."""
from numpy.polynomial.hermite import hermgauss
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.special import logsumexp
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from common import ROOT,OUT,RISK_FIELDS,code,csv_save,load,partitions,positions
from experiment import soft_labels
from models import DecisionLaw
from acquisition import fixed_mask,BUDGETS

def info(moment,prob,k=7):
    """All classes are retained in the entropy integral; candidate shortlist is external."""
    nodes,w=hermgauss(k)
    mix=moment[:,:,None,None]-moment[:,None,:,None]+np.sqrt(2)*nodes
    log_density=logsumexp(-.5*mix**2+np.log(prob.clip(1e-13))[None,None,:,None],axis=2)
    total=-np.einsum("fcq,c,q->f",log_density,prob,w/np.sqrt(np.pi))-.5
    return np.maximum(total,0)

def choose(model,x,p,centers,available,safe,v3=False):
    fact=model.chem.factor
    obs=np.isfinite(x)
    f,d=fact.factor,fact.noise
    H=cho_factor(np.eye(f.shape[1])+(f[obs].T/d[obs])@f[obs])
    rel=centers-cho_solve(H,(centers[:,obs]/d[obs]@f[obs]).T).T@f.T
    var=(d+(f*cho_solve(H,f.T).T).sum(1)).clip(1e-8)
    means=rel/np.sqrt(var)
    upper=.5*np.log1p(p@((means-p@means)**2))
    if v3:
        val=.88*upper/max(upper.mean(),1e-7)+.12*safe
        return np.where(available,val,-np.inf)
    ids=np.flatnonzero(available)
    ids=ids[np.argsort(-upper[ids])][:26]
    assert len(ids)>0
    mi=np.minimum(info(means[:,ids].T,p),upper[ids])
    val=np.full(len(safe),-np.inf)
    val[ids]=.88*mi/max(upper.mean(),1e-7)+.12*safe[ids]
    return val

def run():
    d,X,Y,C,V=load();soft=soft_labels(d);groups=d.meta.origin.fillna("unknown").to_numpy()
    ri=[d.y.columns.get_loc(k) for k in RISK_FIELDS]
    panels=pd.concat([pd.read_csv(ROOT/"reference/v2"/f) for f in ("measurement_panels.csv","measurement_alt_panels.csv")])
    rows=[];masks={}
    for f in partitions():
        g=positions(d,f);i,t=g["dev"],g["test"]
        model=DecisionLaw(X[i],Y[i],C[i],soft[i],groups,ri,d.rules,f["seed"])
        lut=dict(zip(d.x.columns,range(X.shape[1]),strict=True))
        pool=panels[(panels.repeat==f["repeat"])&(panels.fold==f["fold"])&(panels.plan=="hybrid_d_optimal")]
        order=pool.sort_values("rank").field.map(lut).to_numpy(int)
        blank=fixed_mask(X[t],np.broadcast_to(order,(len(t),len(order))),17)
        counts=model.count; centers=np.zeros((len(counts), X.shape[1]))
        np.add.at(centers,C[i],model.train)
        centers=(centers+1.5*model.train.mean(0))/(counts[:,None]+1.5)
        safe=1-np.argsort(order)/len(order)
        available=np.isfinite(X[t])
        for route in ("conditional_mi","v3_bound","fixed"):
            x=blank.copy()
            for b in BUDGETS:
                if route=="fixed":
                    x=fixed_mask(X[t],np.broadcast_to(order,(len(t),len(order))),b)
                else:
                    r=np.arange(len(t))[:,None]
                    had=np.isfinite(x).sum(1).min()
                    while had<b:
                        post=.85*model.pair_probs(model.chem.encode(x))+.15*model.class_prior
                        vec=np.stack([choose(model,xj,pj,centers,aj&~np.isfinite(xj),safe,route=="v3_bound")
                                      for xj,pj,aj in zip(x,post,available,strict=True)])
                        n=min(8,b-had)
                        k=np.argsort(-vec,axis=1)[:,:n]
                        x[r,k]=X[t][r,k]
                        had+=n
                assert np.all(np.isfinite(x).sum(1)==b)
                masks[f"{code(f)}_{route}_{b}"]=np.packbits(np.isfinite(x),axis=1)
                q=model.predict(x)
                rows.append(pd.DataFrame({"beer":d.x.index[t],"repeat":f["repeat"],"fold":f["fold"],"budget":b,"route":route,
                                          "style":C[t],"guess":q["style"]["pair"].argmax(1),
                                          "mae":abs(q["sensory"]["median"]-Y[t]).mean(1),
                                          "brier":(q["risk"]["risk_pool"][:,1]-(V[t]>1.))**2}))
        print(code(f),flush=True)
    out=pd.concat(rows,ignore_index=True);csv_save(out,OUT/"v4_budget_products.csv")
    np.savez_compressed(OUT/"v4_budget_masks.npz",**masks)
    tab=[]
    for k,q in (("paired",out[out.repeat<3]),("alternate",out[out.repeat==3])):
        for (b,r),g in q.groupby(["budget","route"]):
            tab.append({"partition":k,"budget":b,"route":r,"f1":f1_score(g["style"],g.guess,average="macro"),
                        "mae":g.mae.mean(),"brier":g.brier.mean()})
    csv_save(pd.DataFrame(tab),OUT/"v4_budget_summary.csv")

if __name__=="__main__":
    with threadpool_limits(limits=2):run()
