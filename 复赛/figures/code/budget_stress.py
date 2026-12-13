"""Post-selection loss experiment with identical held-out wines and conditional heads."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT, RISK_FIELDS, code, load, partitions, positions
from experiment import soft_labels
from models import DecisionLaw

def run():
    data,X,Y,C,V=load()
    soft=soft_labels(data)
    origin=data.meta.origin.fillna("unknown").to_numpy()
    keys=[data.y.columns.get_loc(k) for k in RISK_FIELDS]
    rows=[]
    budgets=(17,34,68,112)
    losses=(0.,.15,.30,.50)
    with np.load(ROOT/"results/v4_budget_masks.npz") as panels:
        for f in partitions():
            g=positions(data,f); i,t=g["dev"],g["test"]
            model=DecisionLaw(X[i],Y[i],C[i],soft[i],origin,keys,data.rules,f["seed"])
            rank=np.random.default_rng(f["seed"]+8201).random(X[t].shape)
            for budget in budgets:
                for route in ("fixed","v3_bound","conditional_mi"):
                    chosen=np.unpackbits(panels[f"{code(f)}_{route}_{budget}"],axis=1,count=X.shape[1]).astype(bool)
                    assert chosen.sum(axis=1).min()==budget
                    order=np.argsort(np.where(chosen,rank,np.inf),axis=1)
                    for loss in losses:
                        shown=chosen.copy()
                        shown[np.arange(len(t))[:,None],order[:,:round(budget*loss)]]=False
                        subset=np.where(shown,X[t],np.nan)
                        pred=model.predict(subset)
                        n=shown.sum(1)
                        rows.append(pd.DataFrame(dict(beer=data.x.index[t],repeat=f["repeat"],fold=f["fold"],route=route,
                            budget=budget,loss=loss,visible=n,truth=C[t],guess=pred["style"]["pair"].argmax(1),
                            mae=np.abs(pred["sensory"]["median"]-Y[t]).mean(1))))
            print(code(f),flush=True)
    all_rows=pd.concat(rows,ignore_index=True)
    summary=[]
    archived=pd.read_csv(ROOT/"results/v4_budget_summary.csv")
    for (r,b,m),s in all_rows.groupby(["route","budget","loss"]):
        for part,x in (("paired",s[s.repeat<3]),("alternate",s[s.repeat==3])):
            f1=f1_score(x.truth,x.guess,average="macro")
            if m==0:
                prior=archived.query("route==@r and budget==@b and partition==@part").iloc[0]
                assert np.isclose(f1,prior.f1) and np.isclose(x.mae.mean(),prior.mae)
            summary.append(dict(partition=part,route=r,budget=b,loss=m,f1=f1,mae=x.mae.mean(),visible=x.visible.mean(),beer_n=x.beer.nunique()))
    all_rows.to_csv(HERE/"data/budget_stress_products.csv",index=False)
    pd.DataFrame(summary).to_csv(HERE/"data/budget_stress.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(limits=2):run()
