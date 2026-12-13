"""Generate all manuscript panels from archived CSVs, predictions or stated constraints."""
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import rankdata
import numpy as np
import pandas as pd

from common import ROOT, OUT, csv_save, load
from mechanism import MODULES

FIG=ROOT/"figures"
DATA=FIG/"data"
C=["#116b73","#c65d30","#374f87","#8a648f","#648b47","#bd9429","#557288"]
PAL=LinearSegmentedColormap.from_list("teal",["#f5f6ef","#93c8bb","#126e77","#183c53"])
DIV=LinearSegmentedColormap.from_list("diff",["#9d422d","#f3e4cc","#f7f7f4","#8ec4c1","#135462"])
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":8.3,"axes.titlesize":9.2,
 "axes.labelsize":8.1,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,"xtick.labelsize":7.4,
 "ytick.labelsize":7.4,"legend.fontsize":7.0,"legend.frameon":False,"axes.unicode_minus":False,
 "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"path","figure.facecolor":"white","savefig.facecolor":"white"})
NAMES=["乙醇","酒体固形物","乙酯","高级醇","含硫物","苦度","酸度"]
ALIASES=dict(zip(MODULES,NAMES,strict=True))
STYLES=["Low/No alcohol","Blond","Pils/Lager","Tripel","Hoppy","Stout/Porter","Wheat","Kriek"]
MARK=["o","s","^","D","v","P","X","h"]
IDX=[]
def read(name):return pd.read_csv(OUT/(name+".csv"))
def input_data(tag,name,x):
    csv_save(x,DATA/(tag+"_"+name+".csv"))
    return x
def frame(cols=2,h=3.30,ratios=None):
    return plt.subplots(1,cols,figsize=(7.62,h),layout="constrained",gridspec_kw={"width_ratios":ratios} if ratios else None)
def lab(ax,letter,name):
    ax.set_title(letter+"   "+name,loc="left",fontweight="bold",pad=9)
def lines(ax,data,route,col,metric,names,x="rate"):
    for j,(r,label) in enumerate(names.items()):
        v=data[data[route]==r].sort_values(x)
        pos={"V1":0,"V1_explore":1,"V2":2,"V2_margin":3,"V3":4}.get(r,j)
        if len(v): ax.plot(v[x]*(100 if x=="rate" else 1),v[metric],marker=MARK[pos%8],c=C[pos%len(C)],lw=1.6,ms=4,label=label)
    ax.set_xlabel("新增遮盖率（%）" if x=="rate" else "实测字段数")
    ax.grid(axis="y",color="#e1e5e4",lw=.55); ax.legend(loc="best")
def save(fig,tag,title,panels):
    for ext in ("png","svg","pdf"):
        fig.savefig(FIG/(tag+"."+ext),dpi=300)
    plt.close(fig);IDX.append({"figure":tag,"title":title,"panels":panels})

def diagram():
    tag="f01_architecture";fig,axes=frame(h=3.45,ratios=[1.32,1])
    first,second=axes
    nodes=[(.06,.65,.35,.17,"225 项化学测量"),(.57,.65,.35,.17,"可见化学秩与后验"),
           (.04,.33,.40,.17,"231 组两两风格证据"),(.54,.33,.42,.17,"同酒 40 维残差分布"),
           (.06,.04,.35,.17,"一致风格排序"),(.54,.04,.42,.17,"评分、概率与区间")]
    edges=[(0,1),(1,2),(1,3),(2,4),(3,5)]
    for i,j in edges:
        a,b=nodes[i],nodes[j]
        if j==1:start=(a[0]+a[2],a[1]+a[3]/2);end=(b[0],b[1]+b[3]/2)
        else:start=(a[0]+a[2]/2,a[1]);end=(b[0]+b[2]/2,b[1]+b[3])
        first.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="-|>",color="#59757e",lw=1.25))
    for x,y,wi,he,t in nodes:
        first.add_patch(FancyBboxPatch((x,y),wi,he,boxstyle="round,pad=0.011,rounding_size=.012",ec="#688d90",fc="#eff6f3",lw=1.))
        first.text(x+wi/2,y+he/2,t,ha="center",va="center",fontsize=8.5)
    first.axis("off");lab(first,"a","观测子空间和两个输出结构")
    graph=ET.Element("mxfile",host="app.diagrams.net");pg=ET.SubElement(graph,"diagram",name="观测与决策")
    root=ET.SubElement(ET.SubElement(pg,"mxGraphModel"),"root");ET.SubElement(root,"mxCell",id="0");ET.SubElement(root,"mxCell",id="1",parent="0")
    for j,(x,y,wi,he,t) in enumerate(nodes):
        e=ET.SubElement(root,"mxCell",id=str(j+2),value=t,vertex="1",parent="1",style="rounded=1;whiteSpace=wrap;fillColor=#eff6f3;strokeColor=#688d90;fontSize=15;")
        ET.SubElement(e,"mxGeometry",{"x":str(800*x),"y":str(420*(1-y-he)),"width":str(wi*800),"height":str(he*420),"as":"geometry"})
    for j,(a,b) in enumerate(edges):
        e=ET.SubElement(root,"mxCell",id=str(j+20),edge="1",parent="1",source=str(a+2),target=str(b+2),style="endArrow=block;")
        ET.SubElement(e,"mxGeometry",{"relative":"1","as":"geometry"})
    ET.ElementTree(graph).write(FIG/(tag+".drawio"),encoding="utf-8",xml_declaration=True)
    d,_,_,_,_=load()
    with np.load(OUT/"paired/r0_f0.npz") as q:
        p=q["style_pair"][0,0];r=q["style_pair"][3,0];b=int(q["beer"][0,0])
    ids=np.argsort(-np.maximum(p,r))[:5][::-1]; yy=np.arange(5)
    for j,k in enumerate(ids):second.plot([p[k],r[k]],[j,j],color="#a4b9b7",lw=2)
    second.scatter(p[ids],yy,c=C[0],label="0%",s=24);second.scatter(r[ids],yy,c=C[1],marker="D",label="70%",s=21)
    second.set_yticks(yy,labels=np.array(d.class_names)[ids]);second.set_xlabel("归一化风格分值");second.legend()
    lab(second,"b",f"酒款 {b} 的前五个候选")
    input_data(tag,"nodes",pd.DataFrame(nodes,columns=["x","y","width","height","label"]))
    input_data(tag,"edges",pd.DataFrame(edges,columns=["source","target"]))
    input_data(tag,"scores",pd.DataFrame({"beer":b,"style":d.class_names,"complete":p,"heavy":r}))
    save(fig,tag,"观测化学到风格与感官决策",2)

def profile():
    d,_,_,_,_=load();q=read("q1_products");tag="f02_polar"
    fields=["body","aftertaste","alcohol","sweetness","bitternes","F_esters_all","F_hops_all","co2"]
    fl=["酒体","余味","酒精感","甜味","苦味","酯味","酒花味","碳酸感"]
    y=d.y[fields].assign(style=d.style).groupby("style").mean()
    fig,axs=plt.subplots(1,3,subplot_kw={"projection":"polar"},figsize=(7.62,3.05),layout="constrained")
    ang=np.arange(8)*2*np.pi/8.
    for j,(ax,sty) in enumerate(zip(axs,STYLES[:3],strict=True)):
        v=y.loc[sty].to_numpy(); th=np.r_[ang,ang[0]];ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1)
        ax.plot(th,np.r_[v,v[0]],color=C[j],lw=1.7,marker="o",ms=2.4);ax.fill(th,np.r_[v,v[0]],color=C[j],alpha=.10)
        ax.set_rlim(0,6);ax.set_rticks([2,4,6]);ax.set_yticklabels(["2","4","6"],fontsize=6);ax.set_xticks(ang,fl,fontsize=7)
        ax.set_title(f"{'abc'[j]}   {sty}  (n={d.style.eq(sty).sum()})",fontsize=8.6,pad=13);ax.grid(color="#c8d2d1",lw=.55)
    input_data(tag,"mean",y.reset_index());save(fig,tag,"三种风格的原量尺感官画像",3)
    tag="f03_fingerprint";f,ax=frame(h=3.65)
    chem=q.groupby("style")[MODULES].mean()
    sens=y/6
    order=leaves_list(linkage(chem.loc[STYLES],method="average"));order=np.array(STYLES)[order]
    for j,(a,table,columns,norm) in enumerate(zip(ax,[chem.loc[order],sens.loc[order]],[NAMES,fl],["全醇参照经验分位","原均分除以 6"],strict=True)):
        im=a.imshow(table,aspect="auto",cmap=PAL,vmin=0,vmax=1);a.set_xticks(range(len(columns)),columns,rotation=40,ha="right")
        a.set_yticks(range(len(order)),order if j==0 else []);lab(a,"ab"[j],["化学模块","感官维度"][j])
        f.colorbar(im,ax=a,location="bottom",shrink=.70,pad=.03,label=norm)
    input_data(tag,"chem",chem.loc[order].reset_index());input_data(tag,"sens",sens.loc[order].reset_index())
    save(f,tag,"化学与感官的联合指纹",2)

def q1_figs():
    tag="f04_surface";df=input_data(tag,"surface",read("q1_surface"));g=input_data(tag,"support",read("q1_products"))
    v=df.body.to_numpy().reshape(35,35).copy();mask=df.in_projected_hull.to_numpy().reshape(35,35);v[~mask]=np.nan
    x=df.ethanol_percentile.to_numpy().reshape(35,35);y=df.solids_percentile.to_numpy().reshape(35,35)
    fig=plt.figure(figsize=(7.62,3.85),layout="constrained");a=fig.add_subplot(121,projection="3d");b=fig.add_subplot(122)
    a.plot_surface(x,y,v,cmap=PAL,linewidth=.15,edgecolor="#779f9f",alpha=.96)
    a.view_init(25,-126);a.set_xlabel("乙醇分位",labelpad=-3);a.set_ylabel("固形物分位",labelpad=-3)
    a.set_zlabel("酒体（分）",labelpad=-3);a.tick_params(pad=-1,labelsize=6.8);lab(a,"a","两维支持域内的响应面")
    im=b.contourf(x,y,v,levels=11,cmap=PAL);b.scatter(g.ethanol,g.body_solids,s=4,color="#112d38",alpha=.28)
    b.scatter(g.loc[g.low,"ethanol"],g.loc[g.low,"body_solids"],s=30,ec="white",lw=.5,marker="D",c=C[1],label="低醇 8 款")
    b.legend(loc="lower right");b.set(xlabel="乙醇经验分位",ylabel="固形物经验分位");fig.colorbar(im,ax=b,label="酒体（分）",shrink=.72)
    lab(b,"b","样本位置与等响应线");save(fig,tag,"酒体响应曲面与实际样本支持域",2)
    tag="f05_forest";df=input_data(tag,"effects",read("q1_decomposition"));fig,axs=frame(h=3.45)
    for j,(a,k) in enumerate(zip(axs,["body","aftertaste"],strict=True)):
        t=df[df.field==k].set_index("module").loc[MODULES[::-1]]
        for i,(_,v) in enumerate(t.iterrows()):
            a.plot([v.lo,v.hi],[i,i],color=C[j],lw=1.7);a.scatter(v.contribution,i,s=21,c=C[j])
        a.axvline(0,ls=":",color="#555",lw=1);a.set_yticks(range(len(t)),NAMES[::-1] if j==0 else []);a.set_xlabel("拟合差值分摊（分，95% 重抽范围）")
        lab(a,"ab"[j],["酒体","余味"][j])
    save(fig,tag,"低醇风味差值的化学模块分解",2)
    tag="f06_external";ext=input_data(tag,"pairs",read("q1_external_products"));summary=input_data(tag,"rank",read("q1_external_rank"))
    fig,ax=frame(h=3.5);v=ext[ext.field=="body"].dropna();rank=v[["prediction_primary_scale","target_external_scale"]].rank(pct=True)
    for j,h in enumerate(("BEER","NABLAB")):
        k=v.group==h;ax[0].scatter(rank.loc[k].iloc[:,0],rank.loc[k].iloc[:,1],s=15,alpha=.7,c=C[j],marker=MARK[j],label=h)
    ax[0].legend();ax[0].set(xlabel="主数据模型预测的秩",ylabel="外部酒体评分的秩");lab(ax[0],"a","174 款酒的跨研究排序")
    t=summary[summary.group=="all"].sort_values("rho")
    for j,(_,v) in enumerate(t.iterrows()):
        ax[1].plot([v.lo,v.hi],[j,j],color=C[0],lw=2);ax[1].scatter(v.rho,j,c=C[1],s=23)
    ax[1].set_yticks(range(len(t)),t.field);ax[1].axvline(0,c="#555",ls=":");ax[1].set_xlabel("Spearman 相关及 95% 重抽范围");lab(ax[1],"b","五个可对齐端点")
    save(fig,tag,"跨研究感官排序的可迁移性",2)
    tag="f07_falsification";cv=input_data(tag,"cv",read("q1_cv"));beer=input_data(tag,"low",g[g.low])
    fig,ax=frame(h=3.45)
    for j,name in enumerate(["linear","additive","interaction","within_style_shuffle"]):
        y0=[cv.query("field=='body' and model==@name and scheme==@v").error.iloc[0] for v in ("random","style_holdout")]
        ax[0].plot([0,1],y0,lw=1.5,color=C[j],marker=MARK[j],label=["线性","非线性主效应","含交互","风格内打乱"][j])
    ax[0].set_xticks([0,1],["随机留出","整风格留出"]);ax[0].set_ylabel("酒体 MAE（分）");ax[0].legend()
    for j,(k,l) in enumerate([("body","酒体"),("aftertaste","余味")]):
        delta=beer["score_"+k]-beer["fit_"+k];ax[1].scatter(np.arange(len(beer))+(.10 if j else -.10),delta,c=C[j],marker=MARK[j],label=l)
    ax[1].axhline(0,c="#789",lw=.8);ax[1].set_xticks(range(len(beer)),beer.beer.astype(str),rotation=35);ax[1].set(xlabel="低醇酒款编号",ylabel="观测减预测（分）");ax[1].legend()
    lab(ax[0],"a","交互是否改善酒体外推");lab(ax[1],"b","八款低醇酒的留组残差");save(fig,tag,"风格混杂与低醇留组检验",2)

def prediction_figs():
    hist=read("generations");cand=read("candidate_metrics")
    tag="f08_performance";v=input_data(tag,"generations",hist.query("partition=='paired' and mechanism=='mcar'"))
    fig,ax=frame()
    name={"V1":"V1","V1_explore":"V1 探索","V2":"V2","V2_margin":"V2 最大间隔","V3":"V3 内选"}
    lines(ax[0],v,"name",None,"f1",name);ax[0].set_ylabel("宏 F1");lab(ax[0],"a","22 类风格")
    lines(ax[1],v,"name",None,"mae",{k:t for k,t in name.items() if k!="V2_margin"});ax[1].set_ylabel("MAE（分）");lab(ax[1],"b","40 项感官评分")
    save(fig,tag,"三代模型的缺失性能曲线",2)
    tag="f09_failure";conf=input_data(tag,"matrix",read("confusion").query("rate==0.7"));styles=input_data(tag,"styles",read("styles").query("rate==0.7"))
    fig,ax=frame(h=4.30,ratios=[1.65,1]);mat=conf.pivot(index="true",columns="guess",values="frequency")
    order=leaves_list(linkage(mat.to_numpy(),method="average"));mat=mat.iloc[order,order]
    short=lambda v:{"Brett/cofermented":"Brett/coferm.","Flanders old brown":"Fl. old brown","West Flanders ale":"W. Flanders","Low/No alcohol":"Low/No"}.get(v,v)
    ax[0].imshow(mat,aspect="auto",cmap=PAL,vmin=0,vmax=1)
    ax[0].set_yticks(range(len(mat)),[short(k) for k in mat.index],fontsize=6.1);ax[0].set_xticks(range(len(mat)),[short(k) for k in mat.columns],fontsize=5.8,rotation=85)
    ax[0].set_xlabel("预测风格");lab(ax[0],"a","真实风格归一化的混淆矩阵")
    ax[1].scatter(styles.n,styles.recall,c=C[0],s=25,alpha=.82)
    for name,dy in [("Brown",.03),("Faro",.035),("Blond",-.07),("Low/No alcohol",.04)]:
        a=styles[styles["style"]==name].iloc[0];ax[1].annotate(short(name),(a.n,a.recall),xytext=(a.n+1,a.recall+dy),fontsize=6.4)
    ax[1].set(xlabel="独立酒款数",ylabel="召回率",ylim=(-.05,1.06));lab(ax[1],"b","样本数与漏判")
    save(fig,tag,"重缺失时的风格混淆与罕见类",2)
    tag="f10_geometry";ch=input_data(tag,"ablation",read("challenge_metrics"));q=input_data(tag,"stress",hist[hist.name=="V3"])
    fig,ax=frame();ch=ch.query("partition=='paired' and mechanism=='mcar'")
    lines(ax[0],ch,"route",None,"f1",{"rank_factor":"秩与因子","raw_factor":"原尺度因子","median_only":"中位填补","no_pair_shrink":"无对比收缩","ethanol_removed":"删除乙醇"});ax[0].set_ylabel("宏 F1")
    table=q.query("partition=='paired'").pivot(index="mechanism",columns="rate",values="f1").loc[["mcar","by_origin","mnar_low"]]
    table.iloc[:,0]=table.loc["mcar",0.]
    im=ax[1].imshow(table,cmap=PAL,vmin=.20,vmax=.55,aspect="auto")
    for i in range(3):
        for j in range(4):ax[1].text(j,i,f"{table.iloc[i,j]:.3f}",ha="center",va="center",color="white" if table.iloc[i,j]>.37 else "#18292a",fontsize=8)
    ax[1].set_xticks(range(4),["0","30","50","70"]);ax[1].set_yticks(range(3),["随机","按来源组","低值优先"]);ax[1].set_xlabel("新增遮盖率（%）")
    lab(ax[0],"a","固定两两分类头的消融");lab(ax[1],"b","同一主模型的宏 F1");save(fig,tag,"化学结构恢复与缺失机制",2)
    tag="f11_frontier";data=input_data(tag,"models",read("frontier_metrics"))
    fig,ax=frame(h=3.7)
    for j,(metric,models) in enumerate([("f1",{"icl":"原始 TabICL","icl_recover":"结构恢复 TabICL","hybrid":"后期融合","cat_aug":"遮盖增强树","neumiss":"NeuMiss 变体"}),
                    ("brier",{"pfn":"TabPFN","cat_aug":"遮盖增强树","neumiss":"NeuMiss 变体","ungated":"去掩码门"})]):
        subset=data.query("partition=='paired' and evaluated=='frontier' and mechanism=='mcar'")
        lines(ax[j],subset,"route",None,metric,models)
        ax[j].set_ylabel("宏 F1" if j==0 else "Brier 误差");lab(ax[j],"ab"[j],["风格","代理风险"][j])
    save(fig,tag,"预训练模型与监督学习的实测对照",2)
    tag="f12_budget";v=input_data(tag,"budget",read("budget_metrics"));fig,ax=frame()
    for j,(p,a) in enumerate(zip(("paired","alternate"),ax,strict=True)):
        lines(a,v[v.partition==p],"plan",None,"macro_f1",{"adaptive":"自适应","v2_fixed":"V2 固定选测","univariate":"单字段排序","random":"随机"},x="budget")
        a.set_ylabel("宏 F1");lab(a,"ab"[j],["主分区，三轮","另分区，一轮"][j])
    save(fig,tag,"相同测量预算下的风格识别",2)
    tag="f13_assays";v=read("budget_fields").query("plan=='adaptive' and budget==68 and repeat<3")
    freq=v.groupby(["origin","field"],as_index=False).frequency.mean();input_data(tag,"frequency",freq)
    top=freq.sort_values("frequency",ascending=False).iloc[:12].iloc[::-1]
    fig,ax=frame(h=3.6,ratios=[1.1,1])
    ax[0].hlines(np.arange(len(top)),0,top.frequency,color="#a3c5c2",lw=2)
    ax[0].scatter(top.frequency,range(len(top)),s=18,c=C[0]);ax[0].set_yticks(range(len(top)),top.field,fontsize=6.6);ax[0].set(xlabel="字段实测比例",xlim=(0,1.05))
    for j,(name,g) in enumerate(freq.groupby("origin")):
        a=np.sort(g.frequency);ax[1].step(a,np.arange(1,len(a)+1)/len(a),where="post",lw=1.5,c=C[j%len(C)],label=name)
    ax[1].set(xlabel="字段被测比例",ylabel="组内累计字段比例",xlim=(-.02,1.02));ax[1].legend(fontsize=6.3)
    lab(ax[0],"a","高频测量字段");lab(ax[1],"b","按化学来源的选择分布");save(fig,tag,"自适应检测如何分配测量次数",2)

def uncertainty_figs():
    tag="f14_risk";m=read("defects_margins").query("repeat<3 and rate==.7 and mechanism=='mcar'");input_data(tag,"union",m)
    bins=read("reliability").query("rate==.7")
    cal=read("calibrated_products").query("rate==.7 and repeat<3 and mechanism=='mcar' and threshold==1")
    groups=cal.groupby(pd.cut(cal.risk,np.linspace(0,1,9),include_lowest=True),observed=True)
    ext=groups.agg(n=("beer","size"),risk=("risk","mean"),observed=("event","mean")).reset_index(drop=True)
    ext["route"]="calibrated";bins=input_data(tag,"bins",pd.concat([bins,ext],ignore_index=True));fig,ax=frame()
    a,b=ax;a.plot([0,1],[0,1],ls=":",c="#888")
    a.scatter(m.independent_union,m.joint_union,s=7,alpha=.30,color=C[0])
    a.set(xlabel="按边际独立合成的并集概率",ylabel="32 状态模型的并集概率",xlim=(0,1),ylim=(0,1))
    b.plot([0,1],[0,1],ls=":",c="#888")
    for j,(r,n) in enumerate([("selected","内选风险"),("risk_pool","残差组合"),("joint_soft","状态联合"),("calibrated","独立校准")]):
        v=bins[(bins.route==r)&(bins.n>=10)].sort_values("risk")
        b.plot(v.risk,v.observed,marker=MARK[j],c=C[j],lw=1.3,label=n)
    b.set(xlabel="平均预测概率",ylabel="分箱实测发生率",xlim=(0,1),ylim=(0,1));b.legend()
    lab(a,"a","同一组边际概率");lab(b,"b","每箱至少十条留出预测");save(fig,tag,"五项代理缺陷的依赖与校准",2)
    tag="f15_intervals";tab=read("candidate_metrics").query("mechanism=='mcar' and task=='interval' and rate==.7")
    input_data(tag,"points",tab);fig,ax=frame(h=3.55)
    names={"conditional":"局部残差","symmetric":"对称盒","upper":"单上尾","tolerance_upper":"容许上界","union7":"残差原型并集"}
    for j,pt in enumerate(["paired","alternate"]):
        a=ax[j]
        for z,(r,k) in enumerate(names.items()):
            v=tab[(tab.partition==pt)&(tab.route==r)].iloc[0]
            a.scatter(v.width,v.region,c=C[z],s=45,marker=MARK[z],label=k)
        a.axhline(.90,ls="--",lw=.8,c="#915635");a.set(xlabel="平均坐标宽度（0–6 分）",ylabel="整酒联合命中率",ylim=(.81,.965))
        a.legend(loc="lower right",fontsize=6.4);lab(a,"ab"[j],["主分区","另分区"][j])
    save(fig,tag,"四十项感官区域的覆盖和宽度",2)
    tag="f16_transfer";t=input_data(tag,"errors",read("transfer_metrics").query("mechanism=='mcar' and partition=='paired'"));g=read("transfer_gates")
    t2=input_data(tag,"coupling",g.groupby("target",as_index=False).coupling.mean().sort_values("coupling",ascending=False))
    fig,ax=frame(h=3.55);lines(ax[0],t,"route",None,"mae",{"independent":"独立","coupled":"全耦合","gated":"验证集门控"})
    ax[0].set_ylabel("40 项 MAE（分）")
    z=t2.iloc[:10].iloc[::-1];ax[1].barh(z.target,z.coupling,color=C[0],height=.57);ax[1].set_xlabel("内层所选平均耦合强度")
    lab(ax[0],"a","共享输出对感官误差的影响");lab(ax[1],"b","最常接受共享的输出")
    save(fig,tag,"跨任务共享和负迁移控制",2)

def run():
    FIG.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True)
    diagram();profile();q1_figs();prediction_figs();uncertainty_figs()
    csv_save(pd.DataFrame(IDX),FIG/"index.csv")
    print(f"{len(IDX)} figure groups, {sum(r['panels'] for r in IDX)} panels",flush=True)

if __name__=="__main__":run()
