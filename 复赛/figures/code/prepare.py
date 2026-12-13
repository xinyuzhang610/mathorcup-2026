"""Derive revision figure inputs from frozen observations and held-out predictions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT, RISK_FIELDS, load, SCENARIOS
V3=ROOT.with_name("autonomous_solution_v3")
DATA=HERE/"data"
ORIGINAL=ROOT/"visualization_review/source_data"
MODULES={"ethanol":"乙醇","body_solids":"固形物","ethyl_esters":"乙酯","higher_alcohols":"高级醇",
         "sulfur":"含硫物","bitterness":"苦度","acid":"酸度"}
SENS={"body":"酒体","aftertaste":"余味","alcohol":"酒精感","sweetness":"甜味","bitternes":"苦味",
      "F_esters_all":"酯味","F_hops_all":"酒花味","co2":"碳酸感","acidity":"酸味","A_malt_all":"麦芽香",
      "A_hops_all":"酒花香","A_esters_all":"酯香","overall":"总体","dms":"DMS","diacetyl":"二乙酰",
      "X4vg":"4-VG","t2n":"T2N","stale_hops":"陈酒花","acetic":"乙酸味"}
CHEM={"ethanol..v.v.":"乙醇","glycerol":"甘油","ethyl_acetate":"乙酸乙酯","isobutanol":"异丁醇",
      "DMS":"二甲基硫","pH":"pH","bitterness":"苦度","protein.g.L.":"蛋白质",
      "isoamyl_alcohol":"异戊醇","ethyl_hexanoate":"己酸乙酯","acetic_acid.g.L.":"乙酸",
      "phenethyl_alcohol":"苯乙醇"}
GROUP=["Low/No alcohol","Blond","Pils/Lager"]

def original(fid):
    return pd.read_csv(ORIGINAL/(fid+".csv"))

def tidy(parts):
    return pd.concat([v.assign(panel=k) for k,v in parts.items()],ignore_index=True)

def save(tag,records):
    records.to_csv(DATA/(tag+".csv"),index=False,encoding="utf-8-sig")

def correlation(x,y):
    joined=pd.concat([x,y],axis=1)
    return joined.corr(method="spearman").loc[x.columns,y.columns]

def long(matrix):
    return matrix.rename_axis("row").reset_index().melt(id_vars="row",var_name="column",value_name="value")

def predictive():
    values=[]
    for path in sorted((V3/"results/paired").glob("r?_f?.npz")):
        rep=int(path.stem[1]); fold=int(path.stem[-1])
        if rep>=3:
            continue
        with np.load(path) as q, np.load(V3/"results/frontier/catboost"/path.name) as cat:
            for j,(_,r) in enumerate(SCENARIOS[:4]):
                t=q["truth"][j]
                for k,p in {"联合中位数":q["sensory_median"][j],"V3 内选":q["sensory_selected"][j],
                            "CatBoost":cat[f"s{j}_sensory"],"核均值":q["sensory_mean"][j]}.items():
                    a=np.stack([np.broadcast_to(q["beer"][j,:,None],t.shape),t,p],axis=2).reshape(-1,3)
                    d=pd.DataFrame(a,columns=["beer","truth","pred"])
                    d["target"]=np.tile(np.arange(t.shape[1]),len(t))
                    d["repeat"],d["fold"],d["rate"],d["route"]=rep,fold,r,k
                    values.append(d)
    full=pd.concat(values,ignore_index=True)
    full["error"]=(full.pred-full.truth).abs()
    ma=full[full.route=="V3 内选"].groupby(["target","rate"],as_index=False).agg(mae=("error","mean"),rows=("beer","size"))
    save("waterfall",ma)
    t=full[(full.rate.isin([0.,.7])) & full.target.isin([36,37])]
    save("taylor",t[["beer","repeat","fold","target","rate","route","truth","pred"]])

def main():
    d,X,Y,C,V=load()
    assert X.shape==(250,225) and Y.shape==(250,40)
    chem=d.x[list(CHEM)].rename(columns=CHEM)
    m=pd.read_csv(ROOT/"results/q1_products.csv").set_index("beer").reindex(d.x.index)
    mod=m[list(MODULES)].rename(columns=MODULES)
    sy=d.y.rename(columns=SENS)
    style=pd.Series(np.array(d.class_names)[C],index=d.x.index,name="style")
    view=pd.concat([style,mod,sy[list(SENS.values())],d.counts.rename("ratings"),
                    d.x.isna().sum(axis=1).rename("missing"),chem.rename(columns=lambda x:x+"原表")],axis=1)
    save("eda",view.reset_index())
    roses=sy[list(SENS.values())[:8]].join(style)
    save("rose",roses[roses["style"].isin(GROUP)].groupby("style").mean().join(style.value_counts().rename("n")).reset_index())
    fingers=pd.concat([mod,sy[list(SENS.values())[:8]+[SENS[k] for k in RISK_FIELDS]]],axis=1).join(style)
    fingerprints=fingers.groupby("style").mean().join(style.value_counts().rename("n"))
    assert len(fingerprints)==22
    save("fingerprint",fingerprints.reset_index())
    save("surface",original("f04_surface"))
    save("forest_radial",original("f05_forest"))
    save("marginal",original("f06_external"))
    groups=[["酒体","余味","碳酸感"],["麦芽香","酒花香","酯香"],["酒精感","甜味","酸味","苦味"],["DMS","二乙酰","4-VG","T2N","陈酒花"]]
    petals=[long(correlation(mod,sy[items])).assign(group=g) for g,items in zip(["口感","香气","味觉","缺陷评分"],groups,strict=True)]
    save("petals",pd.concat(petals,ignore_index=True))
    mixing=original("f09_failure")
    wide=mixing[mixing.panel=="matrix"][["true","guess","n"]].copy()
    wide=wide[(wide["true"]!=wide.guess)&(wide.n>0)].sort_values(["n","true","guess"],ascending=[False,True,True])
    widest=wide.head(18)
    assert int(wide.n.sum())>int(widest.n.sum())
    save("confusion_chord",widest)
    match=long(correlation(mod,sy[["酒体","余味","甜味","酯香","酒精感","DMS"]]))
    save("mechanism_chord",match)
    modrho=mod.corr(method="spearman")
    save("triangle",tidy({"modules":long(modrho),"links":match}))
    save("radar_net",tidy({"modules":long(modrho),"links":match,"rose":pd.read_csv(DATA/"rose.csv")}))
    save("chem_ring",long(chem.corr(method="spearman")))
    save("pairs",pd.concat([style,chem[["乙醇","甘油","乙酸乙酯","二甲基硫"]].rank(pct=True)],axis=1).reset_index())
    save("ridge",pd.concat([style,chem[["乙醇","甘油","乙酸乙酯"]].rank(pct=True)],axis=1).reset_index())
    pca_input=d.x.rank(pct=True)
    pca_input=pca_input.fillna(pca_input.median())
    pca=PCA(n_components=4).fit(StandardScaler().fit_transform(pca_input))
    pcs=pd.DataFrame(pca.transform(StandardScaler().fit_transform(pca_input)),index=d.x.index,columns=[f"PC{k}" for k in range(1,5)])
    pca_points=pcs.join(style).reset_index()
    pca_points["pc1_pct"],pca_points["pc2_pct"]=100*pca.explained_variance_ratio_[:2]
    links=long(correlation(chem,pcs))
    save("pca",tidy({"points":pca_points,"corr":long(chem.corr(method="spearman")),"loading":links}))
    scores=d.y[list(RISK_FIELDS)].rename(columns=SENS)
    risks=pd.concat([scores, (scores>1).astype(int).rename(columns=lambda x:x+"_事件")],axis=1)
    save("risk_network",risks.reset_index())
    g=pd.read_csv(ROOT/"reference/v3/generations.csv").query("partition=='paired' and mechanism=='mcar' and name in ['V1','V2','V3']")
    t=pd.read_csv(ROOT/"results/v4_summary.csv").query("partition=='paired' and mechanism=='mcar'")
    rows=[]
    for r in (0.,.3,.5,.7):
        q=t[t.rate==r].set_index("route")
        rows.append(dict(rate=r,name="V4",f1=q.loc["selected","f1"],brier=q.loc["exchangeable_panel","brier"],
                         mae=g[(g.rate==r)&(g.name=="V3")].mae.iloc[0],
                         coverage=q.loc["intersection","inside"],width=q.loc["intersection","width"]))
    save("generation_ring",pd.concat([g[["rate","name","f1","brier","mae","coverage","width"]],pd.DataFrame(rows)],ignore_index=True))
    save("intervals_upgrade",tidy({"legacy":original("f15_intervals"),"latest":original("v4_region")}))
    assays=original("f13_assays").drop(columns="panel")
    save("assays_ring",assays)
    save("field_rose",assays.nlargest(16,"frequency"))
    transfer=original("f16_transfer").query("panel=='coupling'").set_index("target")["coupling"]
    s=sy.corr(method="spearman")
    ids=transfer.nlargest(8).index.tolist()+[k for k in ["body","aftertaste","dms","diacetyl"] if k not in transfer.nlargest(8).index]
    fields=[SENS.get(k,k) for k in ids]
    out=long(s.loc[fields,fields])
    groups_transfer={SENS.get(k,k):"香气或滋味" if k.startswith(("A_","F_")) else ("缺陷" if k in RISK_FIELDS else "口感或基本味") for k in ids}
    out["row_group"]=out.row.map(groups_transfer)
    out["column_group"]=out.column.map(groups_transfer)
    out["share_strength"]=out.row.map({SENS.get(k,k):x for k,x in transfer.items()})
    save("transfer_bubble",out)
    predictive()

if __name__=="__main__":main()
