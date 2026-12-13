"""Value of a candidate assay conditional on the chemical profile observed so far."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from common import OUT, ROOT, RISK_FIELDS, code, csv_save, load, partitions, positions
from experiment import soft_labels
from models import DecisionLaw

BUDGETS=(17,34,68,112)

def adaptive_scores(model,partial,prob,centers):
    # In rank space every class has a different mean and the same within-class covariance.
    factor=model.chem.factor
    z=factor.transform(model.chem.ranks(partial))
    output=[]
    for o,p in zip(np.isfinite(z),prob,strict=True):
        F=factor.factor; D=factor.noise
        H=cho_factor(np.eye(F.shape[1])+(F[o].T/D[o])@F[o])
        # Terms depending only on z_O cancel in the between-class variance.
        relative=centers-(cho_solve(H,(centers[:,o]/D[o]@F[o]).T).T@F.T)
        a=relative-p@relative
        between=p@(a*a)
        conditional=D+(F*cho_solve(H,F.T).T).sum(1)
        output.append(.5*np.log1p(between/conditional))
    return np.stack(output)

def fixed_mask(x,order,budget):
    out=np.full_like(x,np.nan)
    for i,r in enumerate(order):
        idx=r[np.isfinite(x[i,r])][:budget]
        out[i,idx]=x[i,idx]
    return out

def run():
    d,X,Y,C,V=load()
    soft=soft_labels(d); groups=d.meta.origin.fillna("unknown").to_numpy()
    rid=[d.y.columns.get_loc(f) for f in RISK_FIELDS]
    panels=pd.concat([pd.read_csv(ROOT/"reference/v2"/name) for name in ("measurement_panels.csv","measurement_alt_panels.csv")])
    all_rows=[]; fields=[]; layouts=[]
    for f in partitions():
        g=positions(d,f);i,t=g["dev"],g["test"]
        model=DecisionLaw(X[i],Y[i],C[i],soft[i],groups,rid,d.rules,f["seed"])
        index=dict(zip(d.x.columns,range(X.shape[1]),strict=True))
        v2=panels[(panels.repeat==f["repeat"])&(panels.fold==f["fold"])&(panels.plan=="hybrid_d_optimal")]
        prior=v2.sort_values("rank").field.map(index).to_numpy(int)
        assert len(prior)==X.shape[1]
        counts=model.count;centers=np.zeros((len(counts),X.shape[1]))
        np.add.at(centers,C[i],model.train)
        centers=(centers+1.5*model.train.mean(0))/(counts[:,None]+1.5)
        global_score=((centers-centers.mean(0))**2).mean(0)
        univ=np.argsort(-global_score)
        rng=np.random.default_rng(f["seed"]+215)
        rand=[rng.random(X[t].shape).argsort(axis=1) for unused in range(2)]
        acquired=fixed_mask(X[t],np.broadcast_to(prior,(len(t),len(prior))),17)
        safe_order=np.argsort(prior)
        for budget in BUDGETS:
            known=np.isfinite(acquired).sum(1)
            while known.min()<budget:
                encoded=model.chem.encode(acquired)
                prob=model.pair_probs(encoded)
                # Retain a little diffuse mass against premature commitment to one class.
                prob=.85*prob+.15*model.class_prior
                info=adaptive_scores(model,acquired,prob,centers)
                priority=.88*info/np.mean(info,axis=1,keepdims=True).clip(1e-7)+.12*(1-safe_order/len(prior))
                available=np.isfinite(X[t])&~np.isfinite(acquired)
                priority=np.where(available,priority,-np.inf)
                add=min(8,budget-int(known.min()))
                choice=np.argsort(-priority,axis=1)[:,:add]
                rr=np.arange(len(t))[:,None]
                acquired[rr,choice]=X[t][rr,choice]
                known=np.isfinite(acquired).sum(1)
            cases={"adaptive":acquired,"v2_fixed":fixed_mask(X[t],np.broadcast_to(prior,(len(t),len(prior))),budget),
                   "univariate":fixed_mask(X[t],np.broadcast_to(univ,(len(t),len(prior))),budget)}
            cases.update({f"random_{k}":fixed_mask(X[t],h,budget) for k,h in enumerate(rand)})
            for name,value in cases.items():
                assert np.all(np.isfinite(value).sum(1)==budget)
                p=model.predict(value)
                style=p["style"]["pair"];y=p["sensory"]["median"];risk=p["risk"]["risk_pool"][:,1]
                df=pd.DataFrame({"beer":d.x.index[t],"repeat":f["repeat"],"fold":f["fold"],"budget":budget,"plan":name,
                                 "style":C[t],"guess":style.argmax(1),"mae":abs(Y[t]-y).mean(1),"risk":risk,"event":V[t]>1,
                                 "brier":((V[t]>1)-risk)**2})
                all_rows.append(df)
                freq=np.isfinite(value).mean(0)
                fields.append(pd.DataFrame({"repeat":f["repeat"],"fold":f["fold"],"budget":budget,"plan":name,
                                            "field":d.x.columns,"origin":groups,"frequency":freq}))
                if name=="adaptive":
                    layouts.append(np.packbits(np.isfinite(value),axis=1))
        print("measure",code(f),flush=True)
    big=pd.concat(all_rows,ignore_index=True)
    csv_save(big,OUT/"budget_products.csv")
    csv_save(pd.concat(fields,ignore_index=True),OUT/"budget_fields.csv")
    np.savez_compressed(OUT/"budget_adaptive_masks.npz",**{f"{code(f)}_b{b}":v for (f,b),v in
             zip([(f,b) for f in partitions() for b in BUDGETS],layouts,strict=True)})
    rows=[]
    big["group"]=big.plan.str.replace(r"random_\d","random",regex=True)
    for name,part in (("paired",big[big.repeat<3]),("alternate",big[big.repeat==3])):
        for (budget,plan),v in part.groupby(["budget","group"]):
            rows.append({"partition":name,"budget":budget,"plan":plan,"macro_f1":f1_score(v["style"],v.guess,average="macro"),
                         "mae":v.mae.mean(),"brier":v.brier.mean(),"beers":v.beer.nunique()})
    csv_save(pd.DataFrame(rows),OUT/"budget_metrics.csv")

if __name__=="__main__":
    with threadpool_limits(limits=2): run()
