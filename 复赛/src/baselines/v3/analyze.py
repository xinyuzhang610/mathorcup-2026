"""Audit-friendly per-product comparisons, uncertainty and degradation from zero masking."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, SCENARIOS, code, csv_save, load, partitions, positions

KEY=["repeat","fold","beer","mechanism","rate"]
K=22

def read_candidates():
    out=[]
    for f in partitions():
        df=pd.read_csv(OUT/"paired"/(code(f)+".csv"))
        out.append(df.rename(columns={"style_true":"style"}))
    return pd.concat(out,ignore_index=True)

def historical():
    with np.load(ROOT/"reference/v1/q2_predictions.npz") as z:
        d=pd.DataFrame({k:z[k] for k in KEY})
        d["style"]=z["style_index"];d["guess"]=z["style_probability"].argmax(1)
        d["mae"]=abs(z["sensory_prediction"]-z["sensory_truth"]).mean(1); d["risk"]=z["proxy_calibrated"][:,1]
        d["event"]=z["proxy_severity"]>1.;d["width"]=(z["joint_hi"]-z["joint_lo"]).mean(1)
        d["coverage"]=((z["sensory_truth"]>=z["joint_lo"]-1e-6)&(z["sensory_truth"]<=z["joint_hi"]+1e-6)).all(1)
        d["name"]="V1"
    e=pd.read_csv(ROOT/"reference/v1/extensions_by_product.csv").query("method=='mask_weighted_graph_tree'").rename(
        columns={"true_style":"style","style_guess":"guess","sensory_absolute_error":"mae","proxy_probability":"risk","proxy_true":"event"})
    e["name"]="V1_explore"
    rows=[d,e[KEY+["style","guess","mae","risk","event","name"]]]
    for f in partitions():
        with np.load(ROOT/"reference/v2"/(code(f)+".npz")) as z:
            v=pd.DataFrame({k:z[k] for k in KEY});v["style"]=z["style_true"];v["guess"]=z["p_style"].argmax(1)
            v["mae"]=abs(z["yhat"]-z["truth"]).mean(1);v["risk"]=z["risk"][:,1];v["event"]=z["severity"]>1.
            v["width"]=(z["symmetric_hi"]-z["symmetric_lo"]).mean(1)
            v["coverage"]=((z["truth"]>=z["symmetric_lo"]-1e-6)&(z["truth"]<=z["symmetric_hi"]+1e-6)).all(1)
            v["name"]="V2";rows.append(v)
    margin=pd.concat([pd.read_csv(ROOT/"reference/v2"/n) for n in ("frontier_margin_by_product.csv","frontier_alt_margin_by_product.csv")])
    margin=margin[margin.technique=="margin_svm"].copy();margin["name"]="V2_margin"
    rows.append(margin[KEY+["style","guess","name"]])
    return pd.concat(rows,ignore_index=True)

def local_points(raw):
    a=raw.query("route=='selected' and task=='style'")[KEY+["guess","style","event"]]
    for task,tag,cols in (("sensory","selected",["mae"]),("risk","selected",["risk"]),("interval","conditional",["coverage","width"])):
        a=a.merge(raw[(raw.task==task)&(raw.route==tag)][KEY+cols],on=KEY,validate="one_to_one")
    a["name"]="V3";return a

def metrics(g):
    out={"n_beers":g.beer.nunique(),"n_predictions":len(g)}
    if "guess" in g and g.guess.notna().all():
        out["f1"]=f1_score(g["style"],g.guess,labels=np.arange(K),average="macro",zero_division=0)
        out["accuracy"]=(g["style"]==g.guess).mean()
    if "risk" in g and g.risk.notna().all():
        out["brier"]=np.mean((g.risk-g.event.astype(float))**2);out["ap"]=average_precision_score(g.event.astype(int),g.risk)
        out["mean_risk"]=g.risk.mean();out["prevalence"]=g.event.mean()
    for col in ("mae","width","coverage","marginal","region"):
        if col in g and g[col].notna().all():out[col]=g[col].astype(float).mean()
    return out

def summaries(points,group):
    output=[]
    for label,sub in (("paired",points[points.repeat<3]),("alternate",points[points.repeat==3])):
        for keys,g in sub.groupby(group,sort=True):
            keys=(keys,) if not isinstance(keys,tuple) else keys
            output.append({"partition":label,**dict(zip(group,keys)),**metrics(g)})
    return pd.DataFrame(output)

def f1_draw(true,pred):
    matrix=np.bincount(true*K+pred,minlength=K*K).reshape(K,K)
    denom=matrix.sum(1)+matrix.sum(0)
    return np.divide(2*np.diag(matrix),denom,out=np.zeros(K),where=denom>0).mean()

def paired_ci(a,b,seed=7018,B=1500):
    merge=a.merge(b,on=KEY,validate="one_to_one",suffixes=("_a","_b")).sort_values(["beer","repeat"])
    if len(merge)!=len(a) or len(merge)!=len(b): raise ValueError("unpaired rows")
    ids=merge.beer.unique();counts=merge.groupby("beer").size()
    assert counts.nunique()==1
    reps=int(counts.iloc[0]); shape=(len(ids),reps)
    rng=np.random.default_rng(seed); output={}
    if "guess_b" in merge and merge.guess_b.notna().all():
        true=merge.style_a.to_numpy(int).reshape(shape);x=merge.guess_a.to_numpy(int).reshape(shape);y=merge.guess_b.to_numpy(int).reshape(shape)
        ii=np.concatenate([rng.choice(ix,(B,len(ix))) for k in np.unique(true[:,0]) if len(ix:=np.flatnonzero(true[:,0]==k))],axis=1)
        vals=np.array([f1_draw(true[j].ravel(),x[j].ravel())-f1_draw(true[j].ravel(),y[j].ravel()) for j in ii])
        output["f1"]=[f1_draw(true.ravel(),x.ravel())-f1_draw(true.ravel(),y.ravel()),*np.quantile(vals,[.025,.975])]
    draws=rng.integers(len(ids),size=(B,len(ids)))
    for k in ("mae","risk","coverage","width"):
        if k+"_b" not in merge or not merge[k+"_b"].notna().all():continue
        x=merge[k+"_a"].to_numpy(float);y=merge[k+"_b"].to_numpy(float)
        if k=="risk":
            truth=merge.event_a.to_numpy(float);x=(x-truth)**2;y=(y-truth)**2
        delta=(x-y).reshape(shape).mean(1);vals=delta[draws].mean(1)
        output["brier" if k=="risk" else k]=[delta.mean(),*np.quantile(vals,[.025,.975])]
    return output

def main():
    d,X,Y,C,V=load();raw=read_candidates();hist=historical();v3=local_points(raw)
    points=pd.concat([hist,v3],ignore_index=True)
    csv_save(summaries(points,["mechanism","rate","name"]),OUT/"generations.csv")
    csv_save(summaries(raw,["mechanism","rate","task","route"]),OUT/"candidate_metrics.csv")
    deltas=[]
    for label in ("V1","V1_explore","V2","V2_margin"):
        for r in (0.,.3,.5,.7):
            subset=points.query("repeat<3 and mechanism=='mcar' and rate==@r")
            for k,(delta,lo,hi) in paired_ci(subset[subset.name=="V3"],subset[subset.name==label]).items():
                deltas.append({"reference":label,"rate":r,"metric":k,"delta":delta,"lo":lo,"hi":hi})
    csv_save(pd.DataFrame(deltas),OUT/"paired_ci.csv")
    s=summaries(v3,["mechanism","rate"])
    for split in ("paired","alternate"):
        base=s[(s.partition==split)&s.rate.eq(0)].iloc[0]
        for metric in ("f1","mae","brier","width","coverage"):
            direction=-1 if metric in ("f1","coverage") else 1
            s.loc[s.partition==split,metric+"_relative"]=direction*(s.loc[s.partition==split,metric]/base[metric]-1)
    csv_save(s,OUT/"degradation.csv")
    per=[];attrs=[];conf=[]
    groups=raw.query("repeat<3 and mechanism=='mcar' and task=='style' and route=='selected'")
    for rate,g in groups.groupby("rate"):
        for k,name in enumerate(d.class_names):
            cut=g[g["style"]==k];freq=np.bincount(cut.guess.astype(int),minlength=K);freq[k]=0
            per.append({"rate":rate,"style":name,"n":cut.beer.nunique(),"recall":(cut.guess==k).mean(),
                        "common_error":d.class_names[freq.argmax()] if freq.max() else "", "mean_confidence":cut.confidence.mean()})
            for j,count in enumerate(np.bincount(cut.guess.astype(int),minlength=K)):
                conf.append({"rate":rate,"true":name,"guess":d.class_names[j],"n":count,"frequency":count/len(cut)})
    for f in partitions():
        with np.load(OUT/"paired"/(code(f)+".npz")) as z:
            for j,(m,r) in enumerate(SCENARIOS):
                yy=z["truth"][j];hat=z["sensory_selected"][j];lo=z["lo_conditional"][j];hi=z["hi_conditional"][j]
                for k,attr in enumerate(d.y.columns):
                    e=np.abs(yy[:,k]-hat[:,k]); ok=(lo[:,k]-1e-6<=yy[:,k])&(yy[:,k]<=hi[:,k]+1e-6)
                    attrs.append({"repeat":f["repeat"],"fold":f["fold"],"mechanism":m,"rate":r,"attribute":attr,"n":len(e),
                                  "mae":e.mean(),"coverage":ok.mean(),"width":(hi[:,k]-lo[:,k]).mean()})
    csv_save(pd.DataFrame(per),OUT/"styles.csv");csv_save(pd.DataFrame(conf),OUT/"confusion.csv")
    csv_save(pd.DataFrame(attrs),OUT/"attributes.csv")
    front=[]
    for folder in (OUT/"frontier").glob("*"):
        files=sorted(folder.glob("r*_f*.csv"))
        if files:front.append(pd.concat([pd.read_csv(p) for p in files]).rename(columns={"class":"style"}))
    if front:
        front=pd.concat(front,ignore_index=True)
        # Each restricted frontier evaluation gets its own exact matched V3 reference.
        bars=[]
        for route,g in front.groupby("route"):
            baseline=g[KEY].merge(v3,on=KEY,validate="one_to_one")
            for typ,frame in (("frontier",g),("matched_V3",baseline)):
                scores=summaries(frame,["mechanism","rate"])
                scores["route"]=route;scores["evaluated"]=typ
                for split in ("paired","alternate"):
                    sub=frame[frame.repeat.lt(3) if split=="paired" else frame.repeat.eq(3)]
                    scores.loc[scores.partition==split,"folds"]=",".join(sorted({f"r{a}_f{b}" for a,b in zip(sub.repeat,sub.fold)}))
                bars.append(scores)
        csv_save(pd.concat(bars),OUT/"frontier_metrics.csv")
    gd=pd.read_csv(OUT/"transfer_products.csv")
    csv_save(summaries(gd,["mechanism","rate","route"]),OUT/"transfer_metrics.csv")
    risk=pd.read_csv(OUT/"defects_products.csv")
    csv_save(summaries(risk,["mechanism","rate","route","threshold"]),OUT/"defects_metrics.csv")
    cal=pd.concat([risk.query("threshold==1 and route in ['joint_soft','guarded']")[KEY+["route","event","risk"]],
                   raw.query("task=='risk' and route in ['risk_pool','selected','prior']")[KEY+["route","event","risk"]]])
    bins=[]
    for (route,r),g in cal.query("repeat<3 and mechanism=='mcar'").groupby(["route","rate"]):
        for band,q in g.groupby(pd.cut(g.risk,bins=np.linspace(0,1,9),include_lowest=True),observed=True):
            bins.append({"route":route,"rate":r,"bin":str(band),"n":len(q),"risk":q.risk.mean(),"observed":q.event.mean()})
    csv_save(pd.DataFrame(bins),OUT/"reliability.csv")
    budgets=pd.read_csv(OUT/"budget_products.csv")
    br=[]
    for split,part in (("paired",budgets[budgets.repeat<3]),("alternate",budgets[budgets.repeat==3])):
        for budget,g in part.groupby("budget"):
            for ref in ("v2_fixed","univariate","random_0","random_1"):
                a=g[g.plan=="adaptive"].copy();b=g[g.plan==ref].copy()
                for frame in (a,b):frame["rate"]=0.;frame["mechanism"]="budget"
                for k,(v,lo,hi) in paired_ci(a,b,B=700).items():
                    br.append({"partition":split,"budget":budget,"reference":ref,"metric":k,"delta":v,"lo":lo,"hi":hi})
    csv_save(pd.DataFrame(br),OUT/"budget_ci.csv")

if __name__=="__main__":
    with threadpool_limits(limits=2):main()
