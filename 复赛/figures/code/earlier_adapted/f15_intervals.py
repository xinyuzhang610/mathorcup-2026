"""Paper panels on identical aggregate data. Mode B implements the selected template layout."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FID = 'f15_intervals'
MODE = "B"
ACCENT=["#117473","#D07149","#495E99","#9D6D93","#697D47","#B08732","#5A6670"]
MARKS=["o","s","^","D","P","v","X"]
MAP=LinearSegmentedColormap.from_list("cedar",["#fbf7ee","#e1d9a9","#a4c4af","#257d82","#14354d"])
M={"ethanol":"乙醇","body_solids":"固形物","ethyl_esters":"乙酯","higher_alcohols":"高级醇","sulfur":"含硫物","bitterness":"苦度","acid":"酸度"}
S={"body":"酒体","aftertaste":"余味","alcohol":"酒精感","sweetness":"甜味","bitternes":"苦味","F_esters_all":"酯味","F_hops_all":"酒花味","co2":"碳酸感","dms":"DMS"}
CN={"paired":"主分区","alternate":"另分区","V1":"V1","V1_explore":"V1 探索","V2":"V2","V2_margin":"V2 最大间隔","V3":"V3",
    "adaptive":"自适应","v2_fixed":"V2 固定","univariate":"单字段","random":"随机","conditional_mi":"混合熵",
    "fixed":"固定顺序","v3_bound":"V3 方差上界","conditional":"局部残差","symmetric":"对称盒",
    "upper":"零下界","tolerance_upper":"容许上界","union7":"原型并集","box":"尺度盒",
    "energy_correlated":"相关椭球","intersection":"盒与椭球交集","v3_head":"V3 分类头","selected":"折内选型",
    "conditional_fusion":"条件融合","neighbours":"化学近邻","multiscale":"多尺度核","exchangeable_panel":"重复评分软标签",
    "hard_kernel":"硬标签","uniform_soft":"固定软权重","v3_calibrated":"V3 校准","independent":"独立","coupled":"全共享",
    "gated":"验证集门控","joint_soft":"联合状态","risk_pool":"残差组合","calibrated":"独立校准","prior":"发生率"}
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":8.6,"axes.labelsize":8.4,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,"axes.unicode_minus":False,
    "legend.fontsize":7.3,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"path","figure.facecolor":"white",
    "savefig.facecolor":"white","xtick.labelsize":7.5,"ytick.labelsize":7.5})

def panel(ax,letter,name):
    ax.set_title(letter+"  "+name,loc="left",fontweight="bold",fontsize=9.5,pad=9)

def pair(h=3.18,**kw):
    return plt.subplots(1,2,figsize=(7.3,h),layout="constrained",**kw)

def legend(ax,**kwargs):ax.legend(**kwargs)
def grid(ax):
    ax.grid(axis="y",color="#d9e2df" if MODE=="B" else "#dedede",linewidth=.65)
    ax.set_axisbelow(True)

def trend(ax,v,key,x,y,names,caption):
    for j,n in enumerate(names):
        a=v[v[key].eq(n)].sort_values(x).dropna(subset=[y])
        if len(a):
            ax.plot(a[x]*(100 if x=="rate" else 1),a[y],c=ACCENT[j],marker=MARKS[j],ms=4.1,lw=1.6,
                    dashes=([4,2] if MODE=="B" and j in (1,3) else []),label=CN.get(n,n),mec="white",mew=.36)
    ax.set(xlabel="新增缺失（%）" if x=="rate" else "成功测量字段数",ylabel=caption)
    ax.set_xticks(sorted(v[x].unique()*(100 if x=="rate" else 1)));grid(ax)

def double_trends(d,selector,x,y,names,cap):
    fig,axs=pair(3.40)
    for j,(ax,sp) in enumerate(zip(axs,("paired","alternate"),strict=True)):
        trend(ax,d[d.partition.eq(sp)],selector,x,y,names,cap);panel(ax,"ab"[j],CN[sp])
    if MODE=="B":
        vals=d[d[selector].isin(names)][y].dropna()
        gap=max(vals.max()-vals.min(),.004)
        for ax in axs:ax.set_ylim(vals.min()-.09*gap,vals.max()+.12*gap)
    legend(axs[0],loc="best",ncol=1)
    return fig

def effect(ax,d,label,x,lower,upper,color):
    y=np.arange(len(d))
    for j,v in enumerate(d.itertuples()):
        ax.hlines(j,getattr(v,lower),getattr(v,upper),color=color,lw=1.7)
    ax.scatter(d[x],y,c=color,marker="D" if MODE=="B" else "o",s=24,edgecolors="white",lw=.4,zorder=5)
    ax.axvline(0,color="#778589",ls="--",lw=.8)
    ax.set_yticks(y,label);ax.grid(axis="y",color="#ebefed",lw=.6);ax.set_axisbelow(True)

def grouped_points(d,kind):
    fig,axs=pair(3.35)
    if kind=="old":
        d=d[~d.route.eq("decision7")]
        x,y="width","region"
        keys=["symmetric","conditional","upper","tolerance_upper","union7"]
    else:
        d=d[d.rate.eq(.7)]
        x,y="width","inside"
        keys=["box","intersection","energy_correlated"]
    minimum=d[d.route.isin(keys)][y].min()
    focus=d[d.route.isin(keys)][x]
    for i,(ax,sp) in enumerate(zip(axs,("paired","alternate"),strict=True)):
        sub=d[d.partition.eq(sp)]
        for j,r in enumerate(keys):
            a=sub[sub.route.eq(r)]
            ax.scatter(a[x],100*a[y],c=ACCENT[j],marker=MARKS[j],s=52,edgecolors="white",lw=.5,label=CN[r],zorder=4)
        ax.axhline(90,c="#637076",ls="--",lw=.8)
        ax.set(xlabel="平均外包宽度（分）",ylabel="整酒联合命中（%）",ylim=(100*minimum-2,97.))
        if MODE=="B":
            ax.set_xlim(focus.min()-.10,focus.max()+.13)
            ax.axhspan(90,97,color="#e4f0eb",alpha=.65,zorder=0)
        grid(ax);panel(ax,"ab"[i],CN[sp])
    legend(axs[1],loc="lower right")
    return fig

def render(df,fid):
    def pick(n):return df[df.panel.eq(n)].drop(columns="panel")
    if fid=="v4_fusion":
        return double_trends(pick("v4"),"route","rate","f1",["v3_head","selected","conditional_fusion","neighbours","multiscale"],"风格宏 F1")
    if fid=="v4_risk":
        return double_trends(pick("v4"),"route","rate","brier",["v3_calibrated","exchangeable_panel","hard_kernel","uniform_soft"],"Brier（越低越好）")
    if fid=="v4_value":
        return double_trends(pick("v4"),"route","budget","f1",["fixed","v3_bound","conditional_mi"],"风格宏 F1")
    if fid=="v4_region":
        return grouped_points(pick("v4"),"new")
    if fid=="f12_budget":
        return double_trends(pick("budget"),"plan","budget","macro_f1",["adaptive","v2_fixed","univariate","random"],"风格宏 F1")
    if fid=="f15_intervals":
        return grouped_points(pick("points"),"old")
    if fid=="f02_polar":
        d=pick("mean").set_index("style")
        fig,axs=plt.subplots(1,3,subplot_kw={"projection":"polar"},figsize=(7.3,3.04),layout="constrained")
        a=np.arange(8)*np.pi/4
        for j,(ax,name) in enumerate(zip(axs,["Low/No alcohol","Blond","Pils/Lager"],strict=True)):
            values=d.loc[name,list(S)[:8]].to_numpy(float)
            ax.set_theta_zero_location("N");ax.set_theta_direction(-1)
            ax.set_xticks(a,list(S.values())[:8],fontsize=7.0);ax.set_ylim(0,6)
            ax.set_rticks([2,4,6]);ax.set_rlabel_position(19);ax.grid(c="#bfcac8",lw=.62)
            ax.spines["polar"].set_color("#6c8488")
            ax.plot(np.r_[a,a[0]],np.r_[values,values[0]],marker=MARKS[j],c=ACCENT[j],lw=1.75,ms=3.5)
            ax.fill(np.r_[a,a[0]],np.r_[values,values[0]],color=ACCENT[j],alpha=.18)
            ax.set_title("abc"[j]+"   "+name+f"  (n={(8,31,11)[j]})",fontsize=8.7,fontweight="bold",pad=14)
        return fig
    if fid=="f03_fingerprint":
        fig,axs=pair(3.55)
        for j,(ax,tag,columns) in enumerate(zip(axs,["chem","sens"],[M,list(S)[:8]],strict=True)):
            d=pick(tag).set_index("style")
            vals=d[list(columns)].to_numpy(float)
            # Source table already holds sensory data on the 0–1 normalized scale.
            labels=list(M.values()) if j==0 else list(S.values())[:8]
            m=ax.imshow(vals,vmin=0,vmax=1,cmap=MAP,aspect="auto",interpolation="nearest")
            ax.set_yticks(range(len(d)),d.index if j==0 else [""]*len(d));ax.set_xticks(range(len(labels)),labels,rotation=35,ha="right")
            ax.set_xticks(np.arange(len(labels)+1)-.5,minor=True);ax.set_yticks(np.arange(len(d)+1)-.5,minor=True)
            ax.grid(which="minor",color="white",lw=.55);ax.tick_params(which="minor",bottom=False,left=False)
            fig.colorbar(m,ax=ax,location="bottom",shrink=.80,pad=.035,label=["全醇经验分位","感官分数／6"][j])
            panel(ax,"ab"[j],["化学模块","品评端点"][j])
        return fig
    if fid=="f04_surface":
        d=pick("surface");s=pick("support")
        fig=plt.figure(figsize=(7.3,3.78),layout="constrained");a=fig.add_subplot(121,projection="3d");b=fig.add_subplot(122)
        X=d.ethanol_percentile.to_numpy().reshape(35,35);Y=d.solids_percentile.to_numpy().reshape(35,35)
        mask=d.in_projected_hull.astype(str).str.lower().eq("true").to_numpy().reshape(35,35)
        Z=np.where(mask,d.body.to_numpy().reshape(35,35),np.nan)
        a.plot_surface(X,Y,Z,cmap=MAP,edgecolor="#777d75",lw=.16,alpha=.91)
        a.contourf(X,Y,Z,zdir="z",offset=2.18,cmap=MAP,levels=11,alpha=.35)
        a.view_init(29,-129);a.set_zlim(2.18,3.9);a.tick_params(axis="both",labelsize=6.5,pad=0)
        a.set(xlabel="乙醇分位",ylabel="固形物分位",zlabel="酒体（分）")
        im=b.contourf(X,Y,Z,levels=11,cmap=MAP)
        b.scatter(s.ethanol,s.body_solids,s=6,c="#214653",alpha=.40,linewidths=0)
        k=s.low.astype(str).str.lower().eq("true");b.scatter(s.loc[k,"ethanol"],s.loc[k,"body_solids"],marker="D",c=ACCENT[1],s=22,lw=.45,edgecolor="white",label="低醇 8 款")
        b.set(xlabel="乙醇经验分位",ylabel="固形物经验分位");b.legend()
        fig.colorbar(im,ax=b,shrink=.72,label="酒体（分）");panel(a,"a","支持域内的响应面");panel(b,"b","实测酒款位置")
        return fig
    if fid=="f05_forest":
        f,(a,b)=pair(3.35,sharex=True)
        for j,(ax,field) in enumerate(zip([a,b],["body","aftertaste"],strict=True)):
            d=pick("effects").query("field==@field").set_index("module").loc[list(M)[::-1]].reset_index()
            effect(ax,d,[M[g] for g in d.module] if j==0 else [""]*len(d),"contribution","lo","hi",ACCENT[j])
            ax.set_xlabel("贡献与 95% 重抽区间（分）");panel(ax,"ab"[j],S[field])
        return f
    if fid=="f06_external":
        f,(a,b)=pair(3.25);d=pick("pairs").query("field=='body'").dropna(subset=["prediction_primary_scale","target_external_scale"])
        levels=d[["prediction_primary_scale","target_external_scale"]].rank(pct=True)
        a.plot([0,1],[0,1],c="#9badad",lw=.8,ls="--")
        for j,s in enumerate(["BEER","NABLAB"]):
            z=levels[d.group.eq(s)]
            a.scatter(z.iloc[:,0],z.iloc[:,1],c=ACCENT[j],marker=MARKS[j],s=13,alpha=.72,label=s)
        a.set(xlabel="预测的秩",ylabel="跨研究实测的秩",xlim=(0,1.02),ylim=(0,1.02));a.legend(loc="upper left")
        d=pick("rank").query("group=='all'").sort_values("rho")
        effect(b,d,[S.get(k,k) for k in d.field],"rho","lo","hi",ACCENT[0])
        b.set_xlabel("Spearman 相关与 95% 重抽区间");panel(a,"a","外部酒体排序");panel(b,"b","全部可对齐端点")
        return f
    if fid=="f08_performance":
        d=pick("generations");f,ax=pair(3.36)
        keys=["V1","V1_explore","V2","V2_margin","V3"]
        for j,(m,cap) in enumerate([("f1","风格宏 F1"),("mae","感官 MAE（分）")]):
            trend(ax[j],d,"name","rate",m,keys,cap);panel(ax[j],"ab"[j],["风格","40 项感官"][j]);legend(ax[j])
        return f
    if fid=="f09_failure":
        from scipy.cluster.hierarchy import linkage,leaves_list
        f,(a,b)=pair(4.2,gridspec_kw={"width_ratios":[1.65,1]})
        d=pick("matrix").pivot(index="true",columns="guess",values="frequency")
        o=leaves_list(linkage(d.to_numpy(),method="average")); d=d.iloc[o,o]
        short=lambda n:{"Low/No alcohol":"Low/No","Brett/cofermented":"Brett/coferm.","West Flanders ale":"W. Flanders","Flanders old brown":"Fl. old brown"}.get(n,n)
        im=a.imshow(d,vmin=0,vmax=1,cmap=MAP,aspect="auto")
        a.set_yticks(range(len(d)),[short(n) for n in d.index],fontsize=6.25);a.set_xticks(range(len(d)),[short(n) for n in d.columns],rotation=90,fontsize=6.2)
        a.set_xlabel("预测风格"); f.colorbar(im,ax=a,shrink=.66,label="真实类别内比例")
        s=pick("styles")
        b.scatter(s.n,s.recall,c=ACCENT[0],s=20,alpha=.85)
        for name in ["Faro","Brown","Brut","Blond","Low/No alcohol"]:
            row=s[s["style"].eq(name)].iloc[0];b.annotate(short(name),(row.n,row.recall),xytext=(3,4),textcoords="offset points",fontsize=6.6)
        b.set(xlabel="独立酒款数",ylabel="召回率",ylim=(-.07,1.04));grid(b)
        panel(a,"a","类内归一混淆率");panel(b,"b","样本量与召回率")
        return f
    if fid=="f13_assays":
        f,(a,b)=pair(3.53,gridspec_kw={"width_ratios":[1.20,1]});d=pick("frequency")
        s=d.nlargest(12,"frequency").sort_values("frequency");ix=np.arange(12)
        a.barh(ix,s.frequency,color=[ACCENT[i%6] for i in pd.Categorical(s.origin).codes],height=.64)
        a.set_yticks(ix,s.field,fontsize=6.7);a.set(xlim=(0,1.03),xlabel="被测比例")
        for j,(k,g) in enumerate(d.groupby("origin")):
            x=np.sort(g.frequency);b.step(x,np.arange(1,len(x)+1)/len(x),c=ACCENT[j],label=k,where="post")
        b.set(xlabel="字段被测比例",ylabel="组内累计比例",xlim=(0,1.03));b.legend(fontsize=6.8)
        panel(a,"a","最高频的十二个字段");panel(b,"b","各来源组的频率分布")
        return f
    if fid=="f14_risk":
        f,(a,b)=pair(3.35);d=pick("union");q=pick("bins")
        for ax in (a,b):
            ax.plot([0,1],[0,1],ls="--",c="#989e9d",lw=.8);ax.set(xlim=(0,1),ylim=(0,1))
        a.scatter(d.independent_union,d.joint_union,c=ACCENT[0],s=10,alpha=.28,linewidths=0)
        a.set(xlabel="边际独立并集",ylabel="32 状态并集")
        for j,k in enumerate(["selected","risk_pool","joint_soft","calibrated"]):
            v=q[q.route.eq(k)&q.n.ge(10)].sort_values("risk")
            b.plot(v.risk,v.observed,c=ACCENT[j],marker=MARKS[j],lw=1.30,ms=3.5,label=CN[k])
        b.set(xlabel="箱内平均预报概率",ylabel="箱内实测阳性率");b.legend()
        panel(a,"a","相同边际下的并集");panel(b,"b","校准分箱")
        return f
    if fid=="f16_transfer":
        f,(a,b)=pair(3.45)
        trend(a,pick("errors"),"route","rate","mae",["independent","coupled","gated"],"感官 MAE（分）");a.legend()
        q=pick("coupling").nlargest(10,"coupling").sort_values("coupling")
        b.barh(np.arange(len(q)),q.coupling,height=.65,color=ACCENT[0]);b.set_yticks(np.arange(len(q)),q.target,fontsize=7)
        b.set_xlabel("内验证选择的平均耦合强度");panel(a,"a","逐场景感官误差");panel(b,"b","最常接受共享的输出")
        return f
    raise ValueError(fid)

def run():
    path=Path(os.environ["DATA_PATH"]);out=Path(os.environ["OUTPUT_DIR"])
    out.mkdir(exist_ok=True,parents=True)
    fig=render(pd.read_csv(path),FID)
    for ext in ("png","svg","pdf"):fig.savefig(out/("figure."+ext),dpi=300)
    plt.close(fig)
if __name__=="__main__":run()
