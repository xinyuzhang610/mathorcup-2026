"""Template-adapted scientific figures. Input CSV and output folder are passed explicitly."""
import os
import re
from pathlib import Path
from matplotlib import use
use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps, colors
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Wedge, Patch, Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list

JOB = 'arc_comparison'
C=["#087682","#b8412d","#4162a0","#a7731f","#794d82","#41754d","#9c355d","#2c7296"]
INK="#17282e"
GRAY="#718087"
GRID="#e2e9e8"
PALE="#f4f7f6"
PN=["Low/No alcohol","Blond","Pils/Lager"]
PS=["低／无醇","Blond","Pils/Lager"]
L=["酒体","余味","酒精感","甜味","苦味","酯味","酒花味","碳酸感"]
DEF=["DMS","二乙酰","4-VG","T2N","陈酒花"]
MOD=["乙醇","固形物","乙酯","高级醇","含硫物","苦度","酸度"]
ABBR={"Low/No alcohol":"Low/No","Brett/cofermented":"Brett/cof.","West Flanders ale":"W. Flanders",
      "Flanders old brown":"Fl. old brown","Stout/Porter":"Stout/Porter"}
DIVERGE=colors.LinearSegmentedColormap.from_list("signed",["#284483","#7ea0d4","#f8f8fa","#e69a72","#a32e36"])
SEQ=colors.LinearSegmentedColormap.from_list("depth",["#eef7f5","#91c7c0","#198795","#264787","#3b2b80"])
plt.rcParams.update({"font.family":["Times New Roman","Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":10,
    "axes.titlesize":11,"axes.labelsize":10,"axes.edgecolor":INK,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.75,"xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.labelcolor":INK,
    "legend.frameon":False,"svg.fonttype":"path","pdf.fonttype":42,"savefig.facecolor":"white"})

def head(a,label,title):
    a.set_title(f"({label})  {title}",loc="left",fontweight="bold",pad=9)

def grid(a,axis="y"):
    a.grid(axis=axis,color=GRID,lw=.55,zorder=0)
    a.set_axisbelow(True)

def bars(ax,theta,h,base=0.,palette=C):
    return ax.bar(theta,h,bottom=base,width=.89*2*np.pi/len(theta),color=palette[:len(theta)],
                  edgecolor="white",linewidth=.9,zorder=4)

def rose_panel(a,vals,label,caption,n=None):
    theta=np.arange(len(L))*2*np.pi/len(L)
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    r0=.37
    r=np.sqrt(r0*r0+np.asarray(vals)/6)
    bars(a,theta,r-r0,r0)
    a.bar(theta,len(theta)*[r0],width=.89*2*np.pi/len(theta),color="#f0f3ef",edgecolor="white",lw=.7,zorder=2)
    a.set_ylim(0,1.1)
    a.set_xticks(theta,L)
    a.tick_params(axis="x",pad=4,labelsize=8)
    a.set_yticks(np.sqrt(r0*r0+np.array([0,2,4,6])/6),["0","2","4","6"],fontsize=7)
    a.set_rlabel_position(24)
    a.yaxis.grid(color="#b7c2c4",linestyle=":",lw=.8)
    a.xaxis.grid(False)
    a.spines["polar"].set_visible(False)
    a.set_title(label+"  "+caption+(f"（n={n:g}）" if n is not None else ""),fontweight="bold",y=1.16)
    for x,y,val in zip(theta,r,vals,strict=True):
        a.text(x,max(r0+.16,y+.025),f"{val:.1f}",ha="center",va="center",fontsize=7,zorder=6,
               bbox=dict(fc="white",ec="none",pad=.25,alpha=.89))

def rose(d):
    fig,ax=plt.subplots(1,3,figsize=(10.7,3.6),subplot_kw={"projection":"polar"})
    for i,(k,lab) in enumerate(zip(PN,PS,strict=True)):
        row=d[d["style"]==k].iloc[0]
        rose_panel(ax[i],row[L].to_numpy(float),"abc"[i],lab,row.n)
    fig.subplots_adjust(left=.055,right=.945,top=.80,bottom=.16,wspace=.47)
    return fig

def heat(a,values,xlab,ylab=None,triangular=False,labels=False):
    n=len(values)
    matrix=np.array(values,float)
    if triangular:matrix[np.triu_indices(n,1)]=np.nan
    im=a.imshow(matrix,vmin=-1,vmax=1,cmap=DIVERGE,interpolation="nearest")
    a.set_xticks(range(len(xlab)),xlab,rotation=38,ha="right")
    a.set_yticks(range(n),xlab if ylab is None else ylab)
    a.tick_params(length=0,labelsize=8)
    for spine in a.spines.values():spine.set_visible(False)
    if labels:
        for (j,k),x in np.ndenumerate(matrix):
            if np.isfinite(x):a.text(k,j,f"{x:.2f}",ha="center",va="center",fontsize=7,color="white" if abs(x)>.73 else INK)
    return im

def link_panel(a,d,left,right,threshold=.20):
    order0=dict(zip(left,np.linspace(.92,.08,len(left)),strict=True))
    order1=dict(zip(right,np.linspace(.86,.14,len(right)),strict=True))
    for x in d[d.value.abs()>=threshold].itertuples():
        if x.row not in order0 or x.column not in order1:continue
        y,z=order0[x.row],order1[x.column]
        path=MplPath([[.23,y],[.46,y],[.52,z],[.78,z]],
                     [MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
        a.add_patch(FancyArrowPatch(path=path,arrowstyle="-",color=C[0] if x.value>=0 else C[1],lw=.45+3.5*abs(x.value),alpha=.47))
    for lab,y in order0.items():
        a.scatter(.22,y,s=27,c=C[0],zorder=5);a.text(.195,y,lab,ha="right",va="center",fontsize=8)
    for lab,y in order1.items():
        a.scatter(.78,y,s=27,c=C[1],zorder=5);a.text(.805,y,lab,ha="left",va="center",fontsize=8)
    a.set(xlim=(-.025,1.03),ylim=(-.035,1.035));a.axis("off")

def matrix_fan(a, matrix, links, targets, threshold, annotate=False):
    # 09_REL_013 and 01_CLU_001 place links on the open diagonal of a square-glyph matrix.
    names = list(matrix.index)
    n = len(names)
    right_x = np.linspace(.74*n,1.43*n,len(targets))
    right_y = np.linspace(n+.72,.64*n,len(targets))
    centers = {key:(i+.5,n-i-.5) for i,key in enumerate(names)}
    outer = dict(zip(targets,zip(right_x,right_y,strict=True),strict=True))
    norm = colors.Normalize(-1,1)
    for i,key in enumerate(names):
        y = n-i-.5
        a.text(-.12,y,key,ha="right",va="center",fontsize=9)
        a.text(i+.5,-.12,key,ha="right",va="top",rotation=43,fontsize=9)
        for j in range(i):
            value = matrix.iloc[i,j]
            a.add_patch(Rectangle((j,y-.5),1,1,fc="white",ec="#adbcc1",lw=.53))
            size = .88*np.sqrt(abs(value))
            a.add_patch(Rectangle((j+.5-size/2,y-size/2),size,size,fc=DIVERGE(norm(value)),ec="none"))
            if annotate and abs(value)>=.20:
                a.text(j+.5,y,f"{value:+.2f}",ha="center",va="center",fontsize=8,
                       color="white" if abs(value)>.74 else INK)
    q = links[links.value.abs()>=threshold].sort_values("value",key=abs)
    for item in q.itertuples():
        if item.row in centers and item.column in outer:
            color = C[0] if item.value>0 else C[1]
            a.add_patch(FancyArrowPatch(centers[item.row],outer[item.column],arrowstyle="-",
                connectionstyle="arc3,rad=-.11",color=color,lw=.62+2.70*abs(item.value),
                alpha=.25+.5*abs(item.value),zorder=3))
    a.scatter(*np.array(list(centers.values())).T,s=38,c=C[0],ec="white",lw=.65,zorder=6)
    a.scatter(*np.array(list(outer.values())).T,s=57,c=C[1],ec="white",lw=.70,zorder=6)
    for key,(x,y) in outer.items():
        a.text(x+.16,y+.18,key,fontsize=9.4,weight="bold",ha="left")
    a.set(xlim=(-1.05,n*1.70),ylim=(-1.,n+1.25),aspect="equal")
    a.axis("off")
    return ScalarMappable(norm=norm,cmap=DIVERGE)

def triangle(d):
    fig,a=plt.subplots(figsize=(9.3,5.7),layout="constrained")
    links=d[d.panel=="links"]
    im=matrix_fan(a,matrix_data(d[d.panel=="modules"],MOD,MOD),links,links.column.unique().tolist(),.20,True)
    bar=fig.colorbar(im,ax=a,shrink=.68,pad=.008,label="Spearman ρ",ticks=[-1,-.5,0,.5,1])
    bar.outline.set_linewidth(.5)
    return fig

def radar_net(d):
    fig=plt.figure(figsize=(10.6,4.8),layout="constrained")
    g=fig.add_gridspec(1,2,width_ratios=[1.24,1])
    a=fig.add_subplot(g[0,0])
    v=d[d.panel=="links"]
    link_panel(a,v,MOD,v.column.unique().tolist());head(a,"a","化学与感官关联｜|ρ| ≥ 0.20")
    a.legend(handles=[Line2D([0],[0],color=C[x],label=y,lw=2) for x,y in enumerate(["ρ > 0","ρ < 0"])],loc="lower center",ncols=2)
    p=fig.add_subplot(g[0,1],projection="polar")
    t=2*np.pi*np.arange(len(L))/len(L)
    p.set_theta_zero_location("N");p.set_theta_direction(-1)
    p.set_xticks(t,L,fontsize=8);p.set_ylim(0,6);p.set_yticks([2,4,6])
    p.grid(color=GRID)
    for i,(k,l) in enumerate(zip(PN,PS,strict=True)):
        r=d[(d.panel=="rose")&(d["style"]==k)][L].iloc[0].to_numpy(float)
        p.plot(np.r_[t,t[0]],np.r_[r,r[0]],marker="o",ms=3,lw=1.3,c=C[i],label=l)
    p.legend(loc="lower center",bbox_to_anchor=(.5,-.23),ncols=3,fontsize=8)
    p.set_title("b  面板原量尺画像",fontweight="bold",pad=15)
    return fig

def pca(d):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.1,5.3),layout="constrained",gridspec_kw={"width_ratios":[.9,1.36]})
    q=d[d.panel=="points"].copy()
    big=q["style"].value_counts().head(4).index.to_list()
    select=list(dict.fromkeys([*PN,*big]))
    q["class"]=q["style"].where(q["style"].isin(select),"其余风格")
    other=q[q["class"]=="其余风格"]
    a.scatter(other.PC1,other.PC2,s=11,marker="o",color="#88999f",alpha=.37,label="其余风格")
    for j,k in enumerate(select):
        v=q[q["class"]==k]
        a.scatter(v.PC1,v.PC2,s=20 if j else 27,marker=["D","o","s","^","v","P","X"][j],c=C[j],alpha=.78,
                  edgecolors="white",lw=.3,label=f"{ABBR.get(k,k)}  {len(v)}")
    a.legend(loc="best",fontsize=7)
    a.set(xlabel=f"PC1（{q.pc1_pct.iloc[0]:.1f}%）",ylabel=f"PC2（{q.pc2_pct.iloc[0]:.1f}%）")
    head(a,"a","225 维化学空间投影");grid(a,"both")
    q=matrix_data(d[d.panel=="corr"])
    im=matrix_fan(b,q,d[d.panel=="loading"],["PC1","PC2","PC3","PC4"],.32)
    head(b,"b","典型化学字段及其与主成分的秩相关")
    fig.colorbar(im,ax=b,location="bottom",shrink=.62,pad=.035,label="Spearman ρ")
    return fig

def chem_ring(d):
    fig=plt.figure(figsize=(8.7,8.0))
    a=fig.add_axes([.035,.12,.93,.84],projection="polar")
    q=matrix_data(d)
    order=leaves_list(linkage(q.to_numpy(float),method="average",optimal_ordering=True))
    q=q.iloc[order,order]
    t=np.linspace(.25,2*np.pi-.26,len(q))
    polar_cells(a,q.to_numpy(),t,.8,.129,False)
    for i,(ang,lab) in enumerate(zip(t,q.columns,strict=True),1):
        edge_label(a,ang,2.6,lab,8.4)
        a.text(.01,.8+(.5+i-1)*.129,str(i),fontsize=6.3,va="center",ha="center")
    a.set_ylim(0,2.87);a.set_axis_off()
    cb=fig.add_axes([.24,.07,.52,.021]);fig.colorbar(ScalarMappable(norm=colors.Normalize(-1,1),cmap=DIVERGE),cax=cb,
                orientation="horizontal",label="Spearman ρ")
    return fig

def risk_network(d):
    fig,ax=plt.subplots(1,2,figsize=(10.7,4.5),layout="constrained",gridspec_kw={"width_ratios":[1,1.10]})
    a,b=ax
    event=d[[m+"_事件" for m in DEF]]
    phi=event.corr().to_numpy()
    t=np.pi/2-2*np.pi*np.arange(5)/5
    xy=np.stack([np.cos(t),np.sin(t)],axis=1)
    for i,j in [(i,j) for i in range(5) for j in range(i+1,5)]:
        q=phi[i,j]
        pair=xy[[i,j]]
        a.plot(pair[:,0],pair[:,1],color=C[0] if q>=0 else C[1],lw=.55+10*abs(q),ls="-" if q>=0 else "--",alpha=.67,zorder=1)
    a.scatter(*xy.T,s=160+1100*event.mean().to_numpy(),c=C[:5],edgecolors="white",linewidths=.9,zorder=4)
    for j,(x,y) in enumerate(xy):
        a.text(x*1.25,y*1.23,DEF[j]+f"\n{100*event.iloc[:,j].mean():.0f}%",ha="center",va="center",fontsize=8.4)
    a.set(xlim=(-1.55,1.55),ylim=(-1.38,1.40),aspect="equal");a.axis("off")
    head(a,"a","超 1 分代理事件的依赖")
    a.legend(handles=[Line2D([0],[0],color=C[0],label="φ ≥ 0"),Line2D([0],[0],color=C[1],label="φ < 0",ls="--")],
             loc="lower center",bbox_to_anchor=(.5,-.05),ncols=2,fontsize=8)
    im=heat(b,d[DEF].corr(method="spearman"),DEF,triangular=True,labels=True);head(b,"b","五项感官原量尺相关")
    fig.colorbar(im,ax=b,shrink=.78,pad=.03,label="Spearman ρ")
    return fig

def interval_plot(d):
    fig,axes=plt.subplots(2,2,figsize=(10.7,6.3),sharex="row",sharey="row",layout="constrained")
    a=d[d.panel=="legacy"];b=d[d.panel=="latest"]
    lookup={"conditional":"V3 局部带","tolerance_upper":"V3 容许上界","symmetric":"V3 对称盒",
            "box":"V4 尺度盒","energy_correlated":"V4 椭球","intersection":"V4 交集"}
    for i,(part,name) in enumerate([("paired","主分区"),("alternate","另分区")]):
        ax=axes[0,i];bx=axes[1,i]; p=a[(a.partition==part)&a.route.isin(list(lookup)[:3])]
        q=b[(b.partition==part)&(b.rate==.7)]
        for j,(key,lab) in enumerate(lookup.items()):
            r=(p if j<3 else q).query("route==@key")
            if not len(r):continue
            row=r.iloc[0]
            cover=row.coverage if j<3 else row.inside
            ax.scatter(row.width,100*cover,s=42,c=C[j],marker=["o","s","D","^","P","X"][j],label=lab,zorder=5)
        ax.axhline(90,ls="--",color=GRAY,lw=.8);ax.axhspan(90,100,fc="#e5f2ea",zorder=0)
        ax.set(xlabel="平均外包宽度／分",ylabel="实际联合命中／%")
        head(ax,"ab"[i],name+"：宽度与实际命中")
        for j,(key,lab) in enumerate(list(lookup.items())[3:]):
            row=q[q.route==key].iloc[0]
            bx.plot([100*row.inside,100*row.outer],[j,j],c=C[j+3],lw=2.3,alpha=.64)
            bx.scatter(100*row.inside,j,c=C[j+3],s=27,zorder=5)
            bx.scatter(100*row.outer,j,facecolors="white",edgecolors=C[j+3],s=33,zorder=5)
        bx.set_yticks(range(3),list(lookup.values())[3:])
        bx.set(xlabel="整向量命中／%",xlim=(81.5,100.3));bx.axvline(90,color=GRAY,ls="--",lw=.8)
        head(bx,"cd"[i],name+"：区域与外包")
    for a in axes.ravel():grid(a)
    axes[0,0].legend(loc="lower right",fontsize=6.9,ncols=2)
    axes[1,0].legend(handles=[Line2D([0],[0],marker="o",color=INK,label="实际集合",ls="none"),
                              Line2D([0],[0],marker="o",markerfacecolor="white",color=INK,label="外包盒",ls="none")],fontsize=7,loc="lower left")
    return fig

def budget_contour(d):
    d=d[d.partition=="paired"]
    fig,ax=plt.subplots(2,3,figsize=(11.0,6.5),sharex=True,sharey=True,layout="constrained")
    titles={"fixed":"固定顺序","v3_bound":"方差上界","conditional_mi":"混合互信息"}
    budgets=np.sort(d.budget.unique());loss=100*np.sort(d.loss.unique())
    for i,(var,lab) in enumerate([("f1","风格宏 F1"),("mae","感官 MAE／分")]):
        lo,hi=d[var].min(),d[var].max()
        levels=np.linspace(lo,hi,9)
        for j,(route,title) in enumerate(titles.items()):
            a=ax[i,j]
            q=d[d.route==route].pivot(index="loss",columns="budget",values=var).reindex(columns=budgets)
            im=a.contourf(budgets,loss,q.to_numpy(),levels=levels,cmap=SEQ if not i else SEQ.reversed())
            b=a.contour(budgets,loss,q.to_numpy(),levels=levels[1:-1:2],colors="#ffffffbb",linewidths=.70)
            a.clabel(b,fontsize=6,fmt="%.2f")
            xy=np.meshgrid(budgets,loss);a.scatter(*xy,s=16,c="#17282e",edgecolors="white",lw=.55,zorder=5)
            a.set_xticks(budgets);a.set_yticks(loss)
            head(a,"abcdef"[i*3+j],title)
            if j==0:a.set_ylabel("选测后新增丢失／%")
            if i==1:a.set_xlabel("原选测预算／字段")
        fig.colorbar(im,ax=ax[i,:].tolist(),shrink=.86,pad=.018,label=lab,format="%.3f")
    return fig

def assay_label(s):
    names={"ethyl..E..linalool":"ethyl (E) linalool","color.EBC.":"色度","ethanol..v.v.":"乙醇","X2.methyl.1.butanol":"2-甲基-1-丁醇",
           "lactic_acid.mg.L.":"乳酸","phenethyl_alcohol":"苯乙醇","E.nerolidol":"橙花叔醇","GFS":"GFS",
           "X.E..beta.ionone":"β-紫罗兰酮","DES":"DES","E.methyl.isoeugenol":"甲基异丁香酚",
           "SO2.mg.L.":"二氧化硫"}
    return names.get(s,s.replace(".mg.L.","").replace(".g.L.","").replace("_"," "))

def assays_ring(d):
    fig=plt.figure(figsize=(10,6.25))
    a=fig.add_axes([.02,.08,.63,.90],projection="polar")
    b=fig.add_axes([.68,.12,.30,.81])
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    d=d.sort_values(["origin","frequency"],ascending=[True,False])
    groups=list(d.origin.unique())
    t=np.arange(len(d))*2*np.pi/len(d)
    a.bar(t,d.frequency,width=2*np.pi/len(d)*.91,bottom=.89,color=[C[groups.index(g)%len(C)] for g in d.origin],
          linewidth=0)
    for v in (0,.25,.5,.75,1):
        a.plot(np.linspace(0,2*np.pi,361),np.full(361,.89+v),color=GRID,lw=.65,zorder=0)
    top=d.nlargest(12,"frequency")
    for key,rank in zip(top.index,range(1,13),strict=True):
        pos=np.flatnonzero(d.index==key)[0]
        angle=t[pos]
        r=1.98+.105*(rank%5)
        a.plot([angle,angle],[.90+d.iloc[pos].frequency,r-.025],c=GRAY,lw=.42)
        a.text(angle,r,str(rank),ha="center",va="center",fontsize=7)
    a.text(0,0,"225 项化学字段",ha="center",va="center",fontsize=11,fontweight="bold")
    a.set_ylim(0,2.4);a.axis("off")
    fig.legend(handles=[Patch(fc=C[j%len(C)],label=k) for j,k in enumerate(groups)],
               loc="lower center",ncols=6,fontsize=8,frameon=False)
    b.set(xlim=(0,1),ylim=(0,13.7))
    b.axis("off")
    b.text(0,13.15,"入选率最高的 12 项",fontsize=10,fontweight="bold")
    for i,(_,v) in enumerate(top.iterrows()):
        y=12-i
        b.hlines(y-.4,0,.98,color=GRID,lw=.6)
        b.text(0,y,f"{i+1:02d}  {assay_label(v.field)}",fontsize=8)
        b.text(.98,y,f"{v.frequency:.0%}",fontsize=8,ha="right")
    return fig

def field_rose(d):
    fig=plt.figure(figsize=(10.4,5.2),layout="constrained")
    g=fig.add_gridspec(1,2,width_ratios=[.95,1.05])
    a=fig.add_subplot(g[0,0],projection="polar");b=fig.add_subplot(g[0,1])
    t=np.linspace(.23,2*np.pi-.23,len(d))
    f=d.frequency.to_numpy(); order=np.arange(len(d)); cs=SEQ(.25+.66*f)
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    a.bar(t,f,width=.87*(t[1]-t[0]),bottom=.3,color=cs,edgecolor="white",lw=.5)
    a.set_ylim(0,1.42);a.set_xticks(t,[f"{j+1:02d}" for j in order],fontsize=8)
    a.set_yticks([.3,.8,1.3],["0%","50%","100%"],fontsize=7)
    a.set_rlabel_position(15);a.xaxis.grid(False);a.yaxis.grid(color=GRID)
    a.set_title("a  字段入选频率玫瑰图",fontweight="bold",pad=15)
    b.barh(order,f,color=cs,height=.71)
    b.set_yticks(order,[f"{j+1:02d}  {assay_label(s)}" for j,s in enumerate(d.field)],fontsize=7.5)
    b.invert_yaxis();b.set(xlim=(0,1.12),xlabel="入选比例")
    for j,v in enumerate(f):b.text(v+.025,j,f"{v:.0%}",va="center",fontsize=7.5)
    head(b,"b","前 16 项测量");grid(b,"x")
    return fig

def bubble(d):
    fig,a=plt.subplots(figsize=(9.0,6.4),layout="constrained")
    name=d[["row","row_group"]].drop_duplicates().sort_values("row_group")
    labels=name.row.tolist()
    mp={k:i for i,k in enumerate(labels)}
    v=d[(d.row.map(mp)>d.column.map(mp))].copy()
    x=v.column.map(mp);y=v.row.map(mp)
    a.scatter(x,y,s=16+365*v.value.abs(),c=v.value,cmap=DIVERGE,vmin=-1,vmax=1,edgecolors="#bcccca",lw=.4)
    a.set_xticks(range(len(labels)),[k.replace("F_","滋味 ").replace("A_","香气 ") for k in labels],rotation=48,ha="right",fontsize=8)
    a.set_yticks(range(len(labels)),labels,fontsize=8)
    cut=np.flatnonzero(name.row_group.to_numpy()[1:]!=name.row_group.to_numpy()[:-1])+.5
    for q in cut:a.axhline(q,c=GRAY,lw=.7,ls="--");a.axvline(q,c=GRAY,lw=.7,ls="--")
    a.grid(color=GRID,ls=":",lw=.45);a.set_axisbelow(True)
    a.set(xlim=(-.7,len(labels)-.3),ylim=(len(labels)-.36,-.65),aspect="equal")
    fig.colorbar(ScalarMappable(norm=colors.Normalize(-1,1),cmap=DIVERGE),ax=a,shrink=.67,pad=.035,label="酒款级 Spearman ρ")
    a.legend(handles=[plt.scatter([],[],s=16+365*k,c="#92bdbd",label=f"|ρ|={k:g}") for k in (.2,.5,.8)],
             loc="upper right",fontsize=8)
    return fig

def waterfall(d):
    fig=plt.figure(figsize=(10.5,5.7),layout="constrained")
    a=fig.add_subplot(111,projection="3d")
    for li,(rate,y) in enumerate(d.groupby("rate")):
        y=y.sort_values("target")
        x=y.target.to_numpy()+1;z=y.mae.to_numpy()
        poly=PolyCollection([list(zip(np.r_[x[0],x,x[-1]],np.r_[0,z,0],strict=True))],facecolor=C[li],alpha=.29)
        a.add_collection3d(poly,zs=[rate*100],zdir="y")
        a.plot(x,np.full(len(x),rate*100),z,lw=1.5,c=C[li])
        a.scatter(x,np.full(len(x),rate*100),z,c=C[li],s=8)
    a.set(xlim=(1,40),ylim=(-3,74),zlim=(0,d.mae.max()*1.12),xlabel="感官指标编号",ylabel="新增缺失／%",zlabel="MAE／分")
    a.set_xticks([1,10,20,30,40]);a.set_yticks([0,30,50,70]);a.view_init(26,-56)
    return fig

def taylor(d):
    fig,axes=plt.subplots(1,2,figsize=(10.6,5.3),subplot_kw={"projection":"polar"})
    fig.subplots_adjust(left=.06,right=.96,top=.86,bottom=.19,wspace=.34)
    series=[]
    for i,(target,lab) in enumerate([(37,"酒体"),(36,"余味")]):
        a=axes[i]
        q=d[d.target==target]
        maxr=max((s.pred.std()/s.truth.std()) for _,s in q.groupby(["rate","route"]))
        maxr=max(1.15,maxr*1.12)
        th=np.linspace(0,np.pi/2,200);ra=np.linspace(0,maxr,200);T,R=np.meshgrid(th,ra)
        e=np.sqrt(R**2+1-2*R*np.cos(T))
        contours=a.contour(T,R,e,levels=[.25,.5,.75,1,1.25],colors="#adbdc1",linewidths=.8,linestyles=":")
        a.clabel(contours,fmt="%.2g",fontsize=8,colors="#566d77")
        a.set_thetamin(0);a.set_thetamax(90);a.set_ylim(0,maxr)
        a.set_xticks(np.arccos([1,.9,.8,.7,.6,.4,.2,0]),["1",".9",".8",".7",".6",".4",".2","0"],fontsize=7.5)
        a.scatter(0,1,marker="*",s=105,c=INK,zorder=5,label="实测")
        for j,(name,t) in enumerate(q.groupby("route")):
            for rate,s in t.groupby("rate"):
                theta=np.arccos(s.pred.corr(s.truth)); r=s.pred.std()/s.truth.std()
                a.scatter(theta,r,marker="o" if rate==0 else "^",s=42,c=C[j],edgecolors="white",lw=.5,zorder=6)
            if i==0:series.append(Line2D([0],[0],marker="s",label=name,ls="none",c=C[j]))
        a.set_title(f"({'ab'[i]}) {lab}",loc="left",fontweight="bold",pad=14)
    fig.legend(handles=series+[Line2D([0],[0],marker="o",color=INK,ls="none",label="0%"),
               Line2D([0],[0],marker="^",color=INK,ls="none",label="70%"),
               Line2D([0],[0],marker="*",color=INK,ls="none",label="实测参照")],
               fontsize=7.4,loc="lower center",bbox_to_anchor=(.5,.042),ncols=7)
    return fig

def ridge(d):
    styles=PN+["Tripel","Stout/Porter","Saison","Hoppy"]
    fig,axes=plt.subplots(1,3,figsize=(10.8,4.1),sharey=True,layout="constrained")
    z=np.linspace(0,1,180)
    for j,(a,lab) in enumerate(zip(axes,["乙醇","甘油","乙酸乙酯"],strict=True)):
        for i,st in enumerate(styles):
            x=d[d["style"]==st][lab].dropna().to_numpy()
            y=gaussian_kde(x)(z); y=.58*y/y.max()
            a.fill_between(z,i,i+y,color=C[i],alpha=.34)
            a.plot(z,i+y,c=C[i],lw=1.15)
            a.plot([np.median(x)]*2,[i,i+.29],c=C[i],lw=1.1)
            a.scatter(x,np.full(len(x),i-.07),s=5,c=C[i],alpha=.45)
            a.plot([0,1],[i,i],c=GRID,lw=.6,zorder=0)
        a.set_yticks(range(len(styles)),[ABBR.get(k,k) for k in styles])
        a.set(xlabel="全队列经验分位",xlim=(0,1),ylim=(-.22,len(styles)-.24))
        head(a,"abc"[j],lab)
    return fig

def pairs(d):
    names=["乙醇","甘油","乙酸乙酯","二甲基硫"];p=d[names].corr(method="spearman")
    fig,axes=plt.subplots(4,4,figsize=(9.4,8.5),layout="constrained")
    groups=d["style"].where(d["style"].isin(PN),"其余风格")
    z=np.linspace(0,1,150)
    for i,x in enumerate(names):
        for j,y in enumerate(names):
            a=axes[i,j];a.set(xlim=(0,1),ylim=(0,1));a.set_xticks([]);a.set_yticks([])
            if i<j:
                r=p.loc[x,y]
                a.set_facecolor(DIVERGE((r+1)/2));a.text(.5,.5,f"{r:+.2f}",fontsize=16,ha="center",va="center")
            else:
                for k,g in enumerate(["其余风格",*PN]):
                    sub=d[groups==g];clr="#9aa8a9" if k==0 else C[k-1]
                    if i>j:
                        a.scatter(sub[y],sub[x],s=9 if k==0 else 14,c=clr,alpha=.4 if k==0 else .77,lw=0)
                    else:
                        rho=gaussian_kde(sub[x].dropna())(z)
                        a.plot(z,rho/max(rho)*.86,c=clr,lw=1);a.fill_between(z,0,rho/max(rho)*.86,color=clr,alpha=.12)
            if i==3:a.set_xlabel(y)
            if j==0:a.set_ylabel(x)
    fig.legend(handles=[Patch(color=C[k],label=x) for k,x in enumerate(PS)]+[Patch(color="#9aa8a9",label="其余风格")],
               loc="upper center",ncols=4,bbox_to_anchor=(.5,1.025),fontsize=8.4)
    return fig

def eda(d):
    fig,axs=plt.subplots(3,3,figsize=(11.4,7.8),layout="constrained")
    aa=axs.ravel()
    freq=d["style"].value_counts()
    aa[0].bar(np.arange(len(freq)),freq,color=SEQ(np.linspace(.85,.2,len(freq))))
    aa[0].set_xticks([0,4,9,14,21],["1","5","10","15","22"]);aa[0].set(xlabel="按酒款数排序的风格",ylabel="酒款数")
    head(aa[0],"a","风格不平衡")
    q=d.missing.value_counts().sort_index();aa[1].bar(q.index,q,color=C[0]);aa[1].set_yscale("log")
    aa[1].set(xlabel="单酒缺测字段",ylabel="酒款数（对数轴）");head(aa[1],"b","化学缺测")
    q=d.ratings.value_counts().sort_index();aa[2].bar(q.index,q,color=C[2]);aa[2].set(xlabel="单酒品评次数",ylabel="酒款数")
    head(aa[2],"c","重复品评")
    for j,(f,lab) in enumerate([("乙醇原表","乙醇"),("甘油原表","甘油"),("乙酸乙酯原表","乙酸乙酯")],3):
        a=aa[j];groups=[d[d["style"]==k][f].dropna() for k in PN]
        result=a.boxplot(groups,tick_labels=PS,patch_artist=True,widths=.55,medianprops=dict(color=INK))
        for i,box in enumerate(result["boxes"]):box.set_facecolor(C[i]);box.set_alpha(.59)
        head(a,"def"[j-3],lab);a.set_ylabel("附件原记录尺度");a.tick_params(axis="x",labelsize=7)
    for j,(x,y) in enumerate([("乙醇","酒体"),("固形物","余味")],6):
        a=aa[j];a.scatter(d[x],d[y],s=10,c="#547886",alpha=.4,lw=0)
        q=d[d["style"]==PN[0]];a.scatter(q[x],q[y],s=23,c=C[1],marker="D",label="低／无醇")
        a.set(xlabel=x+"经验分位",ylabel=y+"／分");head(a,"gh"[j-6],x+"与"+y)
        if j==6:a.legend(loc="upper left",fontsize=7)
    s=(d[DEF]>1).mean()
    aa[8].bar(np.arange(len(s)),100*s.to_numpy(),color=C[:5]);aa[8].set_xticks(range(len(s)),DEF,fontsize=7)
    aa[8].set(ylabel="酒款比例／%");head(aa[8],"i","五项感官代理超阈")
    for a in aa:grid(a)
    return fig


def edge_label(ax,t,r,line,fontsize=7):
    deg=np.rad2deg(t)
    rot=90-deg
    if 90<deg<270:
        rot+=180
    ax.text(t,r,line,ha="center",va="center",rotation=rot,rotation_mode="anchor",fontsize=fontsize)

def fingerprint(d):
    fig=plt.figure(figsize=(9.6,9.0))
    a=fig.add_axes([.015,.15,.97,.82],projection="polar")
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    t=np.linspace(.20,2*np.pi-.20,len(d))
    width=(t[1]-t[0])*.88
    labels=["乙醇","固形物","乙酯","高级醇","含硫物","苦度","酸度"]+L+DEF
    palette=[SEQ,colormaps["YlGnBu"],colormaps["OrRd"]]
    sizes=[7,8,5]
    start=1.38
    ix=0
    for j,size in enumerate(sizes):
        for k in range(size):
            z=d[labels[ix]].to_numpy(float)
            a.bar(t,.127,bottom=start,width=width,color=palette[j](np.clip(z/(1 if j==0 else 6),0,1)),
                  edgecolor="white",linewidth=.45)
            a.text(.004,start+.06,str(ix+1),ha="center",va="center",fontsize=7)
            ix+=1;start+=.143
        start+=.05
    scale=.30/d.n.max()
    a.bar(t,d.n*scale,bottom=start+.46,width=width,color="#54798e",edgecolor="white",linewidth=.65)
    for x,n,style in zip(t,d.n,d["style"],strict=True):
        edge_label(a,x,start+.23,ABBR.get(style,style),7.4)
    a.set_ylim(0,start+.88);a.set_axis_off()
    fig.text(.50,.593,"22 种风格",ha="center",fontsize=15,fontweight="bold")
    ring_keys=[("01–07 化学／全醇经验分位","乙醇、固形物、乙酯、高级醇\n含硫物、苦度、酸度"),
               ("08–15 感官／均分","酒体、余味、酒精感、甜味\n苦味、酯味、酒花味、碳酸感"),
               ("16–20 缺陷／均分","DMS、二乙酰、4-VG\nT2N、陈酒花")]
    for i,((lab,key),cmap,limit) in enumerate(zip(ring_keys,palette,[1,6,6],strict=True)):
        bar=fig.add_axes([.097+i*.286,.078,.235,.014])
        fig.colorbar(ScalarMappable(norm=colors.Normalize(0,limit),cmap=cmap),cax=bar,orientation="horizontal",
                     ticks=[0,limit/2,limit]).ax.tick_params(labelsize=8,pad=1)
        fig.text(.214+i*.286,.111,lab,ha="center",fontsize=8,fontweight="bold")
        fig.text(.214+i*.286,.018,key,ha="center",fontsize=7.8,linespacing=1.3)
    return fig

def surface(d):
    s=d[d.panel=="surface"].copy()
    obs=d[d.panel=="support"].copy()
    fig=plt.figure(figsize=(10.8,7.2),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[1.42,1])
    x=np.sort(s.ethanol_percentile.unique()); y=np.sort(s.solids_percentile.unique())
    for i,(target,lab) in enumerate([("body","酒体"),("aftertaste","余味")]):
        mat=s.assign(z=s[target].where(s.in_projected_hull==True)).pivot(index="solids_percentile",columns="ethanol_percentile",values="z")
        z=mat.to_numpy()
        a=fig.add_subplot(gs[0,i],projection="3d")
        lo,hi=np.nanmin(z),np.nanmax(z)
        norm=colors.Normalize(lo,hi)
        # 05_MPN_004 projects filled contours onto the floor and colors each surface segment by height.
        a.contourf(x,y,z,zdir="z",offset=lo-.18,levels=np.linspace(lo,hi,10),cmap=SEQ,norm=norm,alpha=.80)
        xx,yy=np.meshgrid(x,y)
        stride=max(1,round(len(x)/14))
        keep=np.zeros(z.shape,dtype=bool)
        keep[::stride,::stride]=True
        keep &= np.isfinite(z)
        points=np.column_stack((xx[keep],yy[keep],z[keep]))
        triangulation=Triangulation(points[:,0],points[:,1])
        ii=triangulation.triangles
        edges=np.unique(np.sort(np.concatenate((ii[:,[0,1]],ii[:,[1,2]],ii[:,[2,0]])),axis=1),axis=0)
        lines=points[edges]
        a.add_collection3d(Line3DCollection(lines,colors=SEQ(.26+.72*norm(lines[:,:,2].mean(axis=1))),linewidths=.72))
        a.set(xlim=(0,1),ylim=(0,1),zlim=(lo-.18,hi+.07))
        a.set_box_aspect((1.06,1,.72))
        a.view_init(27,-128)
        a.set(xlabel="乙醇分位",ylabel="固形物分位",zlabel="预测／分")
        a.set_xticks([0,.5,1]);a.set_yticks([0,.5,1])
        a.tick_params(labelsize=8,pad=0)
        head(a,"ab"[i],lab+"响应")
        b=fig.add_subplot(gs[1,i])
        image=b.contourf(x,y,z,levels=np.linspace(lo,hi,10),cmap=SEQ)
        b.contour(x,y,z,levels=np.linspace(lo,hi,6)[1:-1],colors="white",linewidths=.45,alpha=.85)
        full=obs[obs.low==False];low=obs[obs.low==True]
        b.scatter(full.ethanol,full.body_solids,s=8,c="#3a5261",alpha=.40,linewidths=0)
        b.scatter(low.ethanol,low.body_solids,s=31,marker="D",c=C[1],edgecolors="white",lw=.4,label="低／无醇（8 款）")
        fig.colorbar(image,ax=b,shrink=.84,pad=.025,ticks=np.round(np.linspace(lo,hi,4),2),label="预测／分")
        b.set(xlabel="乙醇经验分位",ylabel="固形物经验分位",xlim=(-.025,1.02),ylim=(-.025,1.02))
        b.legend(loc="upper left",fontsize=8)
        head(b,"cd"[i],lab+"支持域")
    return fig

def forest_radial(d):
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),subplot_kw={"projection":"polar"},layout="constrained")
    order=list(d.module.drop_duplicates())
    t=2*np.pi*np.arange(len(order))/len(order)
    space=max(abs(d[["lo","hi"]].to_numpy()).max(),.1)*1.11
    for k,(a,f,title) in enumerate(zip(axes,["body","aftertaste"],["酒体","余味"],strict=True)):
        a.set_theta_zero_location("N");a.set_theta_direction(-1)
        q=d[d.field==f].set_index("module").loc[order]
        for j,(_,r) in enumerate(q.iterrows()):
            clr=C[0] if r.contribution>=0 else C[1]
            a.plot([t[j]]*2,space+np.array([r.lo,r.hi]),c=clr,lw=2,solid_capstyle="round")
            a.scatter(t[j],space+r.contribution,c=clr,s=24,zorder=5,edgecolors="white",linewidths=.4)
        a.plot(np.linspace(0,2*np.pi,300),np.full(300,space),c=GRAY,ls="--",lw=.8)
        a.set_xticks(t,["乙醇","固形物","乙酯","高级醇","含硫物","苦度","酸度"],fontsize=8)
        a.set_yticks([space-.30,space,space+.15],["−0.30","0","+0.15"])
        a.set_ylim(0,2*space)
        a.set_title("ab"[k]+"  "+title+"差值分摊／分",fontweight="bold",pad=15)
        a.grid(color=GRID)
    return fig

def histogram_kde(a,x,y,clr,vertical=False):
    density=gaussian_kde(x)(y)
    if vertical:
        a.plot(density,y,c=clr,lw=1)
        a.fill_betweenx(y,0,density,color=clr,alpha=.22)
    else:
        a.plot(y,density,c=clr,lw=1)
        a.fill_between(y,0,density,color=clr,alpha=.22)

def marginal(d):
    pairs=d[(d.panel=="pairs")&(d.field=="body")].dropna(subset=["target_external_scale","prediction_primary_scale"]).copy()
    pairs["x"]=pairs.prediction_primary_scale.rank(pct=True)
    pairs["y"]=pairs.target_external_scale.rank(pct=True)
    fig=plt.figure(figsize=(10.9,4.35),layout="constrained")
    g=fig.add_gridspec(2,4,width_ratios=[5,1.35,.35,4.3],height_ratios=[1.2,4])
    a=fig.add_subplot(g[1,0]); top=fig.add_subplot(g[0,0],sharex=a);right=fig.add_subplot(g[1,1],sharey=a)
    z=np.linspace(0,1,160)
    for i,(lab,q) in enumerate(pairs.groupby("group")):
        co=C[i]
        a.scatter(q.x,q.y,s=19,marker=["o","D"][i],color=co,alpha=.67,linewidths=.3,edgecolors="white",label=f"{lab} n={len(q)}")
        beta=np.polyfit(q.x,q.y,1)
        a.plot(z,np.polyval(beta,z),color=co,lw=1)
        histogram_kde(top,q.x,z,co)
        histogram_kde(right,q.y,z,co,vertical=True)
    a.plot(z,z,c=GRAY,lw=.7,ls=":")
    a.legend(loc="upper left",fontsize=8)
    top.axis("off");right.axis("off")
    a.set(xlim=(0,1),ylim=(0,1),xlabel="主队列模型预测秩",ylabel="外部酒体实测秩")
    head(top,"a","酒体排序及边际密度")
    b=fig.add_subplot(g[:,3])
    rho=d[(d.panel=="rank")&(d.group=="all")].set_index("field").reindex(["alcohol","body","sweetness","F_esters_all","dms"])
    y=np.arange(len(rho))
    b.errorbar(rho.rho,y,xerr=[rho.rho-rho.lo,rho.hi-rho.rho],fmt="D",c=C[0],ms=5,lw=1.5,capthick=1,capsize=2)
    b.set_yticks(y,["酒精感","酒体","甜味","酯味","DMS"]);b.invert_yaxis()
    b.axvline(0,c=GRAY,lw=.7,ls=":")
    b.set(xlim=(-.07,1.01),xlabel="Spearman ρ 与 95% 重抽区间")
    head(b,"b","可对齐的五个感官端点");grid(b)
    return fig

def matrix_data(d,row=None,col=None):
    return d.pivot(index="row",columns="column",values="value").reindex(index=row if row is not None else d.row.unique(),
                                                                       columns=col if col is not None else d.column.unique())

def polar_cells(a,m,t,r0,height=.18,write=False,span=None):
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    delta=span if span is not None else (t[1]-t[0])*.94
    for j,row in enumerate(m):
        a.bar(t,height*.91,bottom=r0+j*height,width=delta,color=DIVERGE((row+1)/2),edgecolor="white",linewidth=.4)
        if write:
            for ang,val in zip(t,row,strict=True):
                a.text(ang,r0+(j+.44)*height,f"{val:+.2f}",ha="center",va="center",fontsize=6.3,
                       color="white" if abs(val)>.72 else INK)

def petals(d):
    fig=plt.figure(figsize=(10.7,9.1))
    a=fig.add_axes([.025,.10,.95,.86],projection="polar")
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    for j,(g,x) in enumerate(d.groupby("group",sort=False)):
        m=matrix_data(x,MOD)
        offset=j*np.pi/2+.19
        t=np.linspace(offset,offset+1.12,len(m.columns))
        polar_cells(a,m.to_numpy(float),t,.79,.173,True,1.04/len(m.columns))
        for t0,s in zip(t,m.columns,strict=True):
            edge_label(a,t0,2.14,s,8)
        a.text(t.mean(),2.52,g,ha="center",va="center",fontweight="bold",fontsize=9.2)
    a.set_ylim(0,2.72);a.set_axis_off()
    cb=fig.add_axes([.25,.06,.50,.019]);fig.colorbar(ScalarMappable(norm=colors.Normalize(-1,1),cmap=DIVERGE),cax=cb,
                orientation="horizontal",label="酒款级 Spearman ρ")
    return fig

def chord_plot(a,edges,left,right,directed=False):
    labels=left+right
    colors_by_name={label:C[i%len(C)] for i,label in enumerate(labels)}
    incident={label:[] for label in labels}
    q=edges.reset_index(drop=True)
    for i,row in q.iterrows():
        incident[row["row"]].append((i,0,abs(row.value)))
        incident[row["column"]].append((i,1,abs(row.value)))
    total={label:sum(entry[2] for entry in arr) for label,arr in incident.items()}
    gap=.037
    residual=2*np.pi-gap*len(labels)
    shared=.31*residual/len(labels)
    position=np.pi/2+.08
    spans={}
    for label in labels:
        sector_end=position+shared+.69*residual*total[label]/sum(total.values())
        degrees=np.rad2deg([position,sector_end])
        a.add_patch(Wedge((0,0),1.09,*degrees,width=.064,fc="#edf1f2",ec="none"))
        a.add_patch(Wedge((0,0),1.02,*degrees,width=.079,fc=colors_by_name[label],ec="white",lw=.35,zorder=4))
        theta=(position+sector_end)/2
        x,y=1.128*np.cos(theta),1.128*np.sin(theta)
        rotation=(np.rad2deg(theta)+90)%180-90
        a.text(x,y,ABBR.get(label,label),ha="left" if np.cos(theta)>=0 else "right",va="center",
               rotation=rotation,rotation_mode="anchor",fontsize=9.4)
        usable=sector_end-position-.015
        start=position+.0075
        for edge,end,value in incident[label]:
            end_at=start+value/total[label]*usable
            spans[edge,end]=(start,end_at)
            start=end_at
        position=sector_end+gap

    def point(theta,r):
        return r*np.array([np.cos(theta),np.sin(theta)])

    # 06_NET_001 distributes each ribbon along its allocated interval rather than a common node point.
    for i,row in q.sort_values("value",key=abs).iterrows():
        start,end=spans[i,0],spans[i,1]
        a0,a1=[point(t,.944) for t in start]
        r=.855 if directed else .944
        b0,b1=[point(t,r) for t in end]
        target_tip=point(np.mean(end),.944)
        tip=[target_tip] if directed else []
        begin_arc=[point(t,.944) for t in np.linspace(start[1],start[0],12)[1:]]
        target_arc=[point(t,r) for t in np.linspace(end[0],end[1],12)[1:]] if not directed else [*tip,b1]
        verts=[a0,.18*a0,.18*b0,b0,*target_arc,.18*b1,.18*a1,a1,*begin_arc,a0]
        codes=[MplPath.MOVETO]+[MplPath.CURVE4]*3+[MplPath.LINETO]*len(target_arc)+[MplPath.CURVE4]*3+[MplPath.LINETO]*len(begin_arc)+[MplPath.CLOSEPOLY]
        color=colors_by_name[row["row"]] if directed else (C[0] if row.value>=0 else C[1])
        a.add_patch(PathPatch(MplPath(verts,codes),fc=color,ec="white",lw=.24,
                              alpha=.59 if directed else .47,zorder=2))
    a.set(xlim=(-1.61,1.61),ylim=(-1.34,1.34),aspect="equal")
    a.axis("off")

def chord(d,style=False):
    fig,a=plt.subplots(figsize=(8.9,7.0),layout="constrained")
    if style:
        q=d.rename(columns={"true":"row","guess":"column","n":"value"})
        order=pd.unique(q[["row","column"]].to_numpy().ravel()).tolist()
        chord_plot(a,q,order,[],True)
    else:
        q=d[d.value.abs()>=.22]
        chord_plot(a,q,MOD,list(d.column.unique()))
    return fig

def ring_score(d):
    fig=plt.figure(figsize=(9.4,8))
    a=fig.add_axes([.035,.09,.93,.85],projection="polar")
    a.set_theta_zero_location("N");a.set_theta_direction(-1)
    rates=sorted(d.rate.unique())
    names=[("f1","宏 F1",.2,.50),("mae","MAE",.42,.51),("brier","Brier",.23,.26),
           ("coverage","联合命中",.82,.96),("width","平均宽度",3.6,5.1)]
    for j,(var,title,low,high) in enumerate(names):
        t=np.linspace(j*2*np.pi/5+.18,(j+1)*2*np.pi/5-.17,4)
        for k,r in enumerate(rates):
            for z,name in enumerate(["V1","V2","V3","V4"]):
                q=d[(d.name==name)&(d.rate==r)][var].iloc[0]
                score=(q-low)/(high-low)
                if var in ("mae","brier","width"):score=1-score
                a.bar(t[k],.25,bottom=1.19+.267*z,width=.236,color=SEQ(np.clip(score,0,1)),
                      edgecolor="white",linewidth=.65)
                a.text(t[k],1.31+.267*z,f"{q:.3f}" if var!="coverage" else f"{100*q:.1f}",
                       ha="center",va="center",fontsize=6.8,color="white" if score>.65 else INK)
        for x,r in zip(t,rates,strict=True):
            a.text(x,2.31,f"{r:.0%}",ha="center",va="center",fontsize=8)
        a.text(t.mean(),2.70,title,ha="center",va="center",fontsize=10,fontweight="bold")
    a.set_ylim(0,2.96);a.set_axis_off()
    fig.text(.50,.518,"V1  →  V2  →  V3  →  V4",ha="center",fontsize=12)
    return fig

def shap_network(d):
    # ModelViz 10_SEN_011: circular node layout, separate node and edge scales, strongest edges on top.
    fig=plt.figure(figsize=(12,5.0))
    axes=[fig.add_axes([.015,.08,.41,.85]),fig.add_axes([.44,.08,.41,.85])]
    c_node=fig.add_axes([.887,.15,.014,.27])
    c_edge=fig.add_axes([.887,.55,.014,.27])
    node_cmap,col_edge=colormaps["Greens"],colormaps["Purples"]
    node_norm=colors.Normalize(0,d.loc[d.kind=="node","strength"].max())
    edge_norm=colors.Normalize(0,d.loc[d.kind=="edge","strength"].max())
    feature_order=d.loc[d.kind=="node","left"].drop_duplicates().tolist()
    t=np.pi/2-2*np.pi*np.arange(len(feature_order))/len(feature_order)
    xy=np.column_stack([np.cos(t),np.sin(t)])
    mapping=dict(zip(feature_order,xy,strict=True))
    for j,(a,endpoint) in enumerate(zip(axes,["酒体","余味"],strict=True)):
        q=d[d.endpoint==endpoint]
        edge=q[q.kind=="edge"].sort_values("strength")
        edge=edge[edge.strength>0]
        weights=edge_norm(edge.strength.to_numpy())
        segments=[(mapping[v.left],mapping[v.right]) for v in edge.itertuples()]
        palette=col_edge(.24+.76*weights)
        palette[:,3]=.11+.86*weights
        a.add_collection(LineCollection(segments,colors=palette,linewidths=.39+6.6*weights,capstyle="round"))
        strengths=q[q.kind=="node"].set_index("left").loc[feature_order,"strength"].to_numpy()
        levels=node_norm(strengths)
        a.scatter(*xy.T,s=115+515*levels,c=node_cmap(.36+.61*levels),ec="white",lw=.72,zorder=3)
        for name,(x,y) in mapping.items():
            a.text(1.11*x,1.17*y,name,va="center",
                   ha="left" if x>.1 else ("right" if x<-.1 else "center"),fontsize=11.2)
        a.set(xlim=(-1.46,1.46),ylim=(-1.28,1.28),aspect="equal")
        a.axis("off")
        head(a,"ab"[j],endpoint)
    for cax,cmap,norm,label,offset in (
        (c_edge,col_edge,edge_norm,"交互强度／分",.24),(c_node,node_cmap,node_norm,"特征重要性／分",.36)
    ):
        scale=colors.LinearSegmentedColormap.from_list(label,cmap(np.linspace(offset,1,256)))
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=scale),cax=cax,format="%.3f",
                         ticks=MaxNLocator(4))
        bar.set_label(label,labelpad=8,fontsize=9.5)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9,length=2)
    return fig

def arc_comparison(d):
    # ModelViz 02_CMP_001: each category uses its own radius, and value is the swept angle.
    fig,axes=plt.subplots(1,2,figsize=(10.3,5.1),subplot_kw={"projection":"polar"})
    fig.subplots_adjust(left=.04,right=.97,bottom=.045,top=.87,wspace=.19)
    palette=["#003f5c","#374c80","#7a5195","#bc5090","#df566f","#e76a45","#d88b1e","#58508d"]
    max_value=np.ceil(10*d.mae.max())/10
    max_angle=np.deg2rad(304)
    scale=max_angle/max_value
    low=.55
    step=.137
    thick=.096
    top=low+8*step+.06
    theta=np.linspace(0,max_angle,361)
    for j,(rate,a) in enumerate(zip([0.,.7],axes,strict=True)):
        a.set_theta_zero_location("N")
        a.set_theta_direction(-1)
        data=d[np.isclose(d.rate,rate)].sort_values("order")
        for item,color in zip(data.itertuples(),palette,strict=True):
            radius=low+item.order*step
            right=item.mae*scale
            a.fill_between(theta,radius-thick/2,radius+thick/2,color="#f0f2f4",linewidth=0)
            a.fill_between(np.linspace(0,right,201),radius-thick/2,radius+thick/2,color=color,linewidth=0)
            a.annotate(item.label,(0,radius),xytext=(-7,0),textcoords="offset points",
                       ha="right",va="center",fontsize=9.4)
            mark=right-.16
            a.text(mark,radius,f"{item.mae:.3f}",rotation=(-np.rad2deg(mark)+90)%180-90,
                   rotation_mode="anchor",ha="center",va="center",fontsize=8.3,
                   color=INK if item.order in (4,5,6) else "white",fontweight="bold")
        a.plot(theta,np.full_like(theta,top),c="#7f8e98",lw=.8)
        for value in [*np.arange(0,max_value,.2),max_value]:
            angle=value*scale
            a.plot([angle,angle],[top-.023,top+.026],c="#687886",lw=.72)
            a.text(angle,top+.10,f"{value:.2f}",ha="center",va="center",fontsize=9)
        a.set_ylim(0,top+.19)
        a.axis("off")
        head(a,"ab"[j],f"{rate:.0%} 新增随机缺失")
    return fig

ACTIONS={"rose":rose,"fingerprint":fingerprint,"surface":surface,"forest_radial":forest_radial,"marginal":marginal,
         "petals":petals,"mechanism_chord":chord,"confusion_chord":lambda d:chord(d,True),
         "generation_ring":ring_score,"triangle":triangle,"radar_net":radar_net,"pca":pca,"chem_ring":chem_ring,
         "risk_network":risk_network,"intervals_upgrade":interval_plot,"budget_stress":budget_contour,"assays_ring":assays_ring,
         "field_rose":field_rose,"transfer_bubble":bubble,"waterfall":waterfall,"taylor":taylor,
         "ridge":ridge,"pairs":pairs,"eda":eda,"shap_network":shap_network,"arc_comparison":arc_comparison}

def main():
    import sys
    tag=JOB or sys.argv[1]
    base=Path(__file__).resolve().parent
    src=Path(os.environ.get("DATA_PATH",base/"data"/(tag+".csv")))
    out=Path(os.environ.get("OUTPUT_DIR",base/"figures"))
    out.mkdir(exist_ok=True,parents=True)
    obj=ACTIONS[tag](pd.read_csv(src))
    for ext in ("png","svg","pdf"):
        obj.savefig(out/(tag+"."+ext),dpi=450,bbox_inches="tight",pad_inches=.065)
    plt.close(obj)

if __name__=="__main__":main()
