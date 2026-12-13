"""Programmatic figures, with saved plot-source tables and vector exports."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from v1src.data import PROJECT, csv_save


RES=PROJECT/'results'
OUT=PROJECT/'figures'
DAT=OUT/'data'
BLUE='#236493'
TEAL='#007f72'
ORANGE='#bf6931'
PURPLE='#7458a1'
GREY='#626874'
INK='#24292e'


def get(name):
    return pd.read_csv(RES/name)


def theme():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':9,
        'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':INK,'axes.linewidth':.65,
        'axes.unicode_minus':False,'axes.axisbelow':True,'grid.alpha':.18,'legend.fontsize':8,
        'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})


def label(ax,letter,heading):
    ax.set_title(f'{letter}   {heading}',loc='left',fontweight='bold',pad=8)


def save(fig,name,frames):
    for suffix in ('pdf','svg','png'):
        fig.savefig(OUT/(name+'.'+suffix),bbox_inches='tight',pad_inches=.11,dpi=300)
    for tail,frame in frames.items():
        csv_save(frame,DAT/(name+'_'+tail+'.csv'))
    plt.close(fig)


def reference_geometry():
    d=get('q1_joint.csv')
    e=get('q1_mixture_envelopes.csv')
    group=d[d.eligible_ref].groupby('style',as_index=False)[['body','aftertaste']].mean()
    low=d[d.low][['body','aftertaste']].mean().to_numpy()
    anchors=group[group['style'].isin(['Blond','Pils/Lager'])]
    xy=group[['body','aftertaste']].to_numpy()
    H=ConvexHull(xy)
    fig,axes=plt.subplots(1,2,figsize=(9.05,3.7),layout='constrained')
    ax=axes[0]
    ax.add_patch(Polygon(xy[H.vertices],closed=True,facecolor='#d6edf1',edgecolor=TEAL,alpha=.75,lw=1.0,
                         label='21 个风格均值的凸包'))
    ax.scatter(xy[:,0],xy[:,1],s=18,c=TEAL,marker='o',edgecolor='white',lw=.4)
    xy0=anchors[['body','aftertaste']].to_numpy()
    ax.plot(xy0[:,0],xy0[:,1],c=ORANGE,lw=2.3,marker='D',ms=4,label='Blond–Pils/Lager 参照线段')
    subsets=d[d.low]
    ax.scatter(subsets['body'],subsets['aftertaste'],marker='x',c=BLUE,s=23,alpha=.7,label='8 款低/无醇')
    ax.scatter(*low,marker='*',s=115,c=BLUE,edgecolor='white',lw=.6,zorder=4,label='低/无醇组均值')
    ax.annotate('组均值',low,xytext=(9,8),textcoords='offset points',color=BLUE)
    ax.set(xlabel='酒体（分）',ylabel='余味（分）')
    ax.legend(frameon=False,loc='upper left',fontsize=7)
    label(ax,'a','参照均值的凸几何')
    ax=axes[1]
    for c,name,color in [('body','酒体',BLUE),('aftertaste','余味',ORANGE)]:
        w=e[e.field.eq(c)]
        ax.fill_between(w.outside_radius,w.effect_lo,w.effect_hi,color=color,alpha=.20)
        ax.plot(w.outside_radius,w.effect_hi,color=color,label=name,lw=1.7)
        ax.plot(w.outside_radius,w.effect_lo,color=color,lw=1.0,ls='--')
    ax.axhline(0,color=GREY,ls=':',lw=.75)
    ax.set(xlabel='允许分配给其余风格的最大权重 ε',ylabel='低/无醇减参照（分）',xlim=(0,1))
    ax.legend(frameon=False,loc='lower left')
    label(ax,'b','混合参照下的效应范围')
    save(fig,'f1_reference_geometry',{'product':d,'centroids':group,'bounds':e[e.field.isin(['body','aftertaste'])]})


def measurement_map():
    p=get('measurement_panels.csv')
    metrics=get('measurement_budget_metrics.csv')
    first=p[p['rank']<=68]
    tab=pd.crosstab(first.source_group,first.plan)
    order=tab.sum(axis=1).sort_values(ascending=False).index
    mnames=['random','d_optimal','hybrid_d_optimal','univariate_style']
    legend={'random':'随机选测','d_optimal':'潜因子信息','hybrid_d_optimal':'潜因子与类别联合','univariate_style':'单字段类别排序'}
    colors=[GREY,TEAL,BLUE,ORANGE]
    figs,axs=plt.subplots(1,3,figsize=(10.25,3.52),layout='constrained')
    a,b,c=axs
    im=a.imshow(tab.loc[order,['d_optimal','hybrid_d_optimal']].to_numpy()/9.,cmap='Blues',aspect='auto')
    a.set(xticks=[0,1],xticklabels=['潜因子','联合'],yticks=range(len(order)),yticklabels=order)
    for i in range(len(order)):
        for j,x in enumerate(tab.loc[order[i],['d_optimal','hybrid_d_optimal']]):
            a.text(j,i,f'{x/9:.1f}',ha='center',va='center',color='white' if x/9>19 else INK,fontsize=8)
    label(a,'a','68 项方案的化学来源')
    figs.colorbar(im,ax=a,shrink=.65,label='每折平均入选数')
    for tag,col in zip(mnames,colors,strict=True):
        d=metrics[metrics.plan.eq(tag)]
        b.plot(d.budget,d.style_macro_f1,lw=1.5,c=col,marker='o',ms=4,label=legend[tag])
        c.scatter(d.combined_information,d.mae,c=col,s=24+(.19*d.budget),alpha=.92,edgecolor='white')
        c.plot(d.combined_information,d.mae,c=col,lw=.75,alpha=.7)
    b.set(xlabel='实际测量字段数',ylabel='风格宏 F1',xticks=[34,68,112])
    c.set(xlabel='联合 log-det 信息（nat）',ylabel='40 项 MAE（分）')
    b.grid(axis='y')
    c.grid()
    b.legend(loc='lower right',frameon=False,fontsize=6.9)
    label(b,'b','固定测量预算')
    label(c,'c','信息目标与感官误差')
    save(figs,'f2_measurement',{'panels':tab.reset_index(),'metrics':metrics})


def performance():
    d=get('paired_metrics.csv')
    frontier=get('frontier_margins.csv')
    p=d[(d.mechanism.eq('mcar'))&d.route.isin(['v1_frozen','v1_exploratory','v2_selected','kernel','boost','gaussian','overlap'])]
    choices={'v1_frozen':(GREY,'V1 冻结','x'),'v1_exploratory':(PURPLE,'V1 探索','D'),
         'v2_selected':(BLUE,'V2 内选','o'),'kernel':(TEAL,'后验积分核','s'),
         'boost':(ORANGE,'缺失增强树','^'),'gaussian':('#717a24','观测似然','P'),
         'overlap':('#897566','共测核','v')}
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.95),layout='constrained')
    a,b,c=axes
    for name,(co,s,m) in choices.items():
        q=p[p.route.eq(name)]
        a.plot(100*q.rate,q.macro_f1,color=co,linestyle='--' if name.startswith('v1') else '-',marker=m,ms=4,
               lw=1.6 if name=='v2_selected' else .95,label=s)
        if name in ('v1_frozen','v1_exploratory','v2_selected','kernel','boost'):
            b.plot(100*q.rate,q.mae,color=co,marker=m,ms=4,
                   linestyle='--' if name.startswith('v1') else '-',lw=1.6 if name=='v2_selected' else .95)
    a.legend(loc='upper center',bbox_to_anchor=(.51,-.20),frameon=False,fontsize=7.3,ncols=2)
    for ax,z in [(a,'风格宏 F1'),(b,'40 项 MAE（分）')]:
        ax.set(xlabel='新增随机缺失（%）',ylabel=z,xticks=[0,30,50,70])
        ax.grid(axis='y')
    modes=('mcar','by_origin','mnar_low')
    order=['v1_frozen','v1_exploratory','v2_selected','kernel','boost']
    h=d[(d.rate.eq(.7))&d.route.isin(order)].pivot(index='route',columns='mechanism',values='macro_f1').loc[order,modes]
    im=c.imshow(h.to_numpy(),vmin=.12,vmax=.37,aspect='auto',cmap='YlGnBu')
    c.set(xticks=range(3),xticklabels=['随机','按来源块','低值优先'],yticks=range(len(order)),
          yticklabels=[choices[k][1] for k in order])
    for i in range(len(order)):
        for j,v in enumerate(h.iloc[i]):
            c.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.32 else INK,fontsize=8)
    fig.colorbar(im,ax=c,shrink=.72)
    label(a,'a','风格识别')
    label(b,'b','感官预测')
    label(c,'c','三类严重缺失')
    save(fig,'f3_performance',{'curves':p,'heatmap':h.reset_index(),'margin_routes':frontier})


def conformal():
    metrics=get('paired_metrics.csv')
    us=get('frontier_intervals.csv')
    core=metrics[metrics.route.isin(['v1_frozen','interval_symmetric','interval_card','interval_gap_card'])][
        ['mechanism','rate','route','coverage','width']]
    us=us.rename(columns={'technique':'route'})
    allm=pd.concat([core,us[core.columns]],ignore_index=True)
    fig,(a,b,c)=plt.subplots(1,3,figsize=(10.45,3.42),layout='constrained')
    shapes={'v1_frozen':(GREY,'V1 对称盒','x'),'interval_symmetric':(BLUE,'V2 对称盒','o'),
            'interval_card':(ORANGE,'双侧异方差＋卡片','^'),
            'interval_gap_card':(PURPLE,'父子差分闭包','P'),
            'upper_static':(TEAL,'零下界＋训练上尾','s'),
            'upper_adapt':('#507b3a','上尾位置修正','D'),
            'upper_local_tail':('#a0546d','上尾比例修正','v')}
    q=allm[(allm.mechanism.eq('mcar'))]
    for s,(co,tag,marker) in shapes.items():
        f=q[q.route.eq(s)]
        a.plot(100*f.rate,f.width,c=co,lw=1.1,ms=3,marker=marker,label=tag)
        o=f[f.rate.eq(.7)].iloc[0]
        b.scatter(o.width,100*o.coverage,c=co,marker=marker,s=37,label=tag)
    a.set(xlabel='新增随机缺失（%）',ylabel='40 项平均区间宽度（分）',xticks=[0,30,50,70])
    a.grid(axis='y')
    b.axhline(90,c=GREY,lw=.8,ls=':')
    b.set(xlabel='宽度（分）',ylabel='同时覆盖（%）')
    b.legend(frameon=False,loc='lower right',fontsize=6.2)
    # An observed score pair and bounds from fixed fold 0, first saved beer.
    with np.load(RES/'folds/r0_f0.npz',allow_pickle=False) as file:
        known=np.flatnonzero(file['mechanism']=='mcar')
        idx=known[-1]
        beer=int(file['beer'][idx])
        p=[0,1]
        lo=file['symmetric_lo'][idx,p]; hi=file['symmetric_hi'][idx,p]
        true=file['truth'][idx,p]
        candidate=file['yhat'][idx,p]
    with np.load(RES/'frontier_intervals_bounds.npz',allow_pickle=False) as f:
        mask=(f['beer']==beer)&(f['repeat']==0)&(f['fold']==0)&(f['mechanism']=='mcar')&(f['rate']==.7)&(f['technique']=='upper_static')
        k=np.flatnonzero(mask)[0]
        u=f['hi'][k,p]
    poly0=Rectangle(lo,*(hi-lo),ec=BLUE,fc=BLUE,alpha=.14,label='V2 对称投影')
    c.add_patch(poly0)
    poly=np.array([[0.,0.],[u[0],0.],[u[0],min(u[0],u[1])],[min(u[0],u[1]),min(u[0],u[1])]])
    c.add_patch(Polygon(poly,closed=True,ec=TEAL,fc=TEAL,alpha=.25,label='评分卡约束下的上尾投影'))
    c.plot([0,6],[0,6],color=GREY,lw=.7,ls=':')
    c.scatter(*true,marker='*',c=INK,s=56,zorder=5,label='该酒实测')
    c.scatter(*candidate,marker='o',c=ORANGE,s=25,zorder=5,label='预测均分')
    c.set(xlim=(0,min(6,max(u[0],hi[0])+1)),ylim=(0,min(6,max(u[1],hi[1])+1)),
          xlabel='麦芽香气上位项（分）',ylabel='谷物香气细项（分）')
    c.legend(frameon=False,loc='upper left',fontsize=6.4)
    label(a,'a','尺度分配的反例与改进')
    label(b,'b','70% 缺失覆盖与宽度')
    label(c,'c','评分卡的二维可行域')
    save(fig,'f4_conformal',{'coverage':allm,'example':pd.DataFrame({'beer':[beer]*2,'lo':lo,'hi':hi,
                                                  'upper_static':u,'prediction':candidate,'truth':true})})


def proxy_measurement():
    a=get('q1_panel_proxy_stability.csv')
    b=get('paired_metrics.csv')
    c=get('frontier_risk_sets.csv')
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.43),layout='constrained')
    left,mid,right=axes
    for ok,tag,col in [(False,'观测未超阈',BLUE),(True,'观测超阈',ORANGE)]:
        ar=a[a.observed_proxy.eq(ok)]
        left.hist(ar.bootstrap_flip_probability,bins=np.linspace(0,1,16),histtype='stepfilled',
                  alpha=.32,color=col,label=tag)
    left.axvline(.2,color=GREY,ls=':',lw=.75)
    left.set(xlabel='重抽品评记录的标签翻转概率',ylabel='酒款数')
    left.legend(frameon=False)
    subset=b[(b.mechanism.eq('mcar'))&b.route.isin(['v1_frozen','v1_exploratory','v2_selected','risk_kernel','risk_prior'])]
    names={'v1_frozen':(GREY,'V1 冻结'),'v1_exploratory':(PURPLE,'V1 探索'),'v2_selected':(BLUE,'V2 内选'),
           'risk_kernel':(TEAL,'直接积分核'),'risk_prior':(ORANGE,'发生率')}
    for key,g in subset.groupby('route'):
        col,tag=names[key]
        mid.plot(100*g.rate,g.brier,c=col,lw=1.3,marker='o',ms=3,label=tag)
    mid.set(xticks=[0,30,50,70],xlabel='新增随机缺失（%）',ylabel='Brier 分数')
    mid.grid(axis='y')
    mid.legend(frameon=False,fontsize=6.5)
    cc=pd.crosstab(c.loc[c.mechanism.eq('mcar'),'rate'],c.loc[c.mechanism.eq('mcar'),'decision'],normalize='index')
    base=np.zeros(len(cc))
    for col,tag,color in [('no_alert','未预警',TEAL),('alert','预警',ORANGE),('review','待复测',GREY)]:
        w=cc[col].to_numpy() if col in cc else np.zeros(len(cc))
        right.bar(100*cc.index,w,bottom=base,width=12,label=tag,color=color)
        base+=w
    right.set(xlabel='新增随机缺失（%）',ylabel='决定比例',xticks=[0,30,50,70],ylim=(0,1))
    right.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.36),ncol=3,fontsize=7)
    label(left,'a','代理标签的重复性')
    label(mid,'b','风险概率误差')
    label(right,'c','按类共形预警集')
    save(fig,'f5_risk',{'panel_stability':a,'prediction':subset,'deferral':cc.reset_index()})


def main():
    DAT.mkdir(parents=True,exist_ok=True)
    theme()
    for f in (reference_geometry,measurement_map,performance,conformal,proxy_measurement):
        f()


if __name__=='__main__':
    main()

