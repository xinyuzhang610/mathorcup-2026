"""Fixed-decision ablations distinguish rank geometry, structural recovery and ethanol."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import ROOT,OUT,RISK_FIELDS,SCENARIOS,code,csv_save,load,mask_set,partitions,positions
from experiment import soft_labels
from models import DecisionLaw,RankChemistry
from v2models import FactorChemistry

class Raw:
    def __init__(self,x):
        self.factor=FactorChemistry(x,rank=28)
    def encode(self,x):
        return self.factor.posterior(x)[0]

class Fill(RankChemistry):
    def encode(self,x):
        return np.nan_to_num(self.factor.transform(self.ranks(x)))


def run():
    d,X,Y,C,V=load();soft=soft_labels(d);G=d.meta.origin.fillna("unknown").to_numpy()
    ri=[d.y.columns.get_loc(f) for f in RISK_FIELDS]
    rows=[]
    for f in partitions():
        g=positions(d,f);i,t=g["dev"],g["test"]
        masks=mask_set(X,t,i,G,f["seed"]+80)
        for name in ("rank_factor","raw_factor","median_only","ethanol_removed","no_pair_shrink"):
            ix=np.arange(X.shape[1])
            if name=="ethanol_removed":ix=ix[ix!=d.x.columns.get_loc("ethanol..v.v.")]
            x=X[i][:,ix]
            chem=Raw(x) if name=="raw_factor" else Fill(x) if name=="median_only" else RankChemistry(x)
            model=DecisionLaw(x,Y[i],C[i],soft[i],G[ix],ri,d.rules,f["seed"],chemistry=chem)
            if name=="no_pair_shrink":
                centers=np.stack([model.train[C[i]==k].mean(0) if np.any(C[i]==k) else model.train.mean(0) for k in range(22)])
                mat=centers[model.a]-centers[model.b]
                model.loading=mat/np.linalg.norm(mat,axis=1,keepdims=True).clip(.1)
                model.intercept=-((centers[model.a]+centers[model.b])*.5*model.loading).sum(1)
            for m,r in SCENARIOS:
                pred=model.pair_probs(chem.encode(masks[(m,r)][:,ix]))
                rows.append(pd.DataFrame({"repeat":f["repeat"],"fold":f["fold"],"beer":d.x.index[t],"mechanism":m,
                              "rate":r,"route":name,"style":C[t],"guess":pred.argmax(1),"confidence":pred.max(1)}))
    csv_save(pd.concat(rows,ignore_index=True),OUT/"challenge_products.csv")
    from analyze import summaries
    csv_save(summaries(pd.concat(rows,ignore_index=True),["mechanism","rate","route"]),OUT/"challenge_metrics.csv")

if __name__=="__main__":
    with threadpool_limits(limits=2):run()
