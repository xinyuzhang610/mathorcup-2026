"""Record paired uncertainty, coverage of strong baselines and estimated label fragility."""
import json
import numpy as np
import pandas as pd
from common import ROOT,OUT,THRESH,csv_save,load,partitions,code
from analyze import paired_ci
from experiment import soft_labels

def main():
    d,X,Y,C,V=load()
    df=pd.read_csv(OUT/"v4_trials.csv");bas=pd.read_csv(ROOT/"reference/v3/generations.csv")
    strong=pd.read_csv(ROOT/"reference/v3/calibrated_metrics.csv")
    budget=pd.read_csv(OUT/"v4_budget_products.csv")
    pairs=[]; classes=[]
    for name,df0,b0 in (("paired",df[df.repeat<3],budget[budget.repeat<3]),("alternate",df[df.repeat==3],budget[budget.repeat==3])):
        for r in (0.,.3,.5,.7):
            f=df0[df0.rate.eq(r)&df0.mechanism.eq("mcar")]
            for task,pick,ref in (("style","selected","v3_head"),("style","conditional_fusion","v3_head"),
                                   ("risk","exchangeable_panel","v3_calibrated"),("risk","uniform_soft","v3_calibrated")):
                g=f[f.task==task]
                if task=="risk": g=g[g.threshold==1].rename(columns={"prob":"risk"})
                a=g[g.route==pick];b=g[g.route==ref]
                for k,(x,l,u) in paired_ci(a,b,B=1100).items():
                    pairs.append({"partition":name,"setting":r,"task":task,"route":pick,"ref":ref,"metric":k,"delta":x,"lo":l,"hi":u})
            s=f[f.task.eq("style")].pivot(index=["repeat","fold","beer","style"],columns="route",values="guess").reset_index()
            for k,z in s.groupby("style"):
                a=z.v3_head==k;b=z.conditional_fusion==k
                classes.append({"partition":name,"rate":r,"style":d.class_names[k],"beers":z.beer.nunique(),
                                "v3_correct":a.sum(),"fusion_correct":b.sum(),"both":(a&b).sum(),
                                "only_v3":(a&~b).sum(),"only_fusion":(b&~a).sum(),"both_wrong":(~a&~b).sum()})
        for b in (34,68,112):
            g=b0[b0.budget.eq(b)].assign(mechanism="measure",rate=0.)
            for ref in ("v3_bound","fixed"):
                a=g[g.route=="conditional_mi"];c=g[g.route==ref]
                for k,(x,l,u) in paired_ci(a,c,B=1100).items():
                    pairs.append({"partition":name,"setting":b,"task":"measurement","route":"conditional_mi","ref":ref,
                                  "metric":k,"delta":x,"lo":l,"hi":u})
    csv_save(pd.DataFrame(pairs),OUT/"v4_deltas.csv")
    csv_save(pd.DataFrame(classes),OUT/"v4_style_complement.csv")
    probs=soft_labels(d);cnt=d.counts.to_numpy()
    panel=pd.DataFrame({"beer":d.x.index,"ratings":cnt,"severity":V})
    for j,q in enumerate(THRESH):
        panel[f"bootstrap_prob_{q:g}"]=probs[:,j]
        panel[f"disagree_{q:g}"]=np.where(V>q,1-probs[:,j],probs[:,j])
    csv_save(panel,OUT/"v4_panel_fragility.csv")
    panel["distance"]=abs(panel.severity-1)
    b=panel.groupby(pd.cut(panel.distance,[-.001,.15,.35,.6,6],include_lowest=True),observed=True).agg(
        n=("beer","size"),mean_panel=("ratings","mean"),mean_disagree=("disagree_1","mean"))
    csv_save(b.reset_index(),OUT/"v4_fragility_summary.csv")

if __name__=="__main__":main()
