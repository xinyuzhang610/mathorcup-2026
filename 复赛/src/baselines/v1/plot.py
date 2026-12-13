"""Make all manuscript visuals from the saved numerical outputs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import PROJECT, csv_save


BLUE, TEAL, ORANGE, PURPLE, GREY = '#24537a', '#007f79', '#be6a24', '#81517f', '#5c6671'
COLORS = {'prior': GREY, 'independent': ORANGE, 'graph': TEAL, 'trees': PURPLE, 'selected': BLUE}
MARKERS = {'prior': 'x', 'independent': '^', 'graph': 's', 'trees': 'D', 'selected': 'o'}
NAMES = {'prior':'均值或先验', 'independent':'独立模型', 'graph':'折内图修复', 'trees':'极端随机树', 'selected':'内层选型'}
MODULES = {'origin: Hops':'酒花来源', 'origin: Malt':'麦芽来源', 'origin: Others':'其他来源',
           'origin: Spices':'香料来源', 'origin: Wild flora':'混合菌群来源', 'origin: Yeast':'酵母来源',
           'higher alcohols':'高级醇', 'ethyl esters':'乙酯', 'sulfur volatiles':'含硫挥发物',
           'fermentable sugars':'可发酵糖', 'residual body components':'酒体相关组分', 'aldehydes':'醛类'}


def set_theme():
    plt.rcParams.update({
        'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
        'font.size': 9, 'axes.titlesize':10, 'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8,
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.6, 'axes.axisbelow':True,
        'axes.edgecolor':'#424a50', 'grid.alpha':.2, 'pdf.fonttype':42, 'svg.fonttype':'none',
        'savefig.facecolor':'white', 'axes.unicode_minus':False, 'legend.fontsize':8,
    })


def title(ax, letter, label):
    ax.set_title(f'{letter}   {label}', loc='left', pad=8, fontweight='bold')


def save(fig, path):
    for ext in ('png','pdf','svg'):
        fig.savefig(path.with_suffix('.'+ext), dpi=300, bbox_inches='tight', pad_inches=.11)
    plt.close(fig)


def magnitude_plot(ax, table, colors, xlabel):
    y = np.arange(len(table))
    ax.axvline(0, color=GREY, linewidth=.8, linestyle=':')
    for i, row in enumerate(table.itertuples()):
        ax.plot([row.bootstrap_lo, row.bootstrap_hi], [i,i], color=colors[i], lw=1.25)
        ax.scatter(row.mean_shift, i, color=colors[i], s=23, zorder=3)
    ax.set(yticks=y, yticklabels=table['label'], xlabel=xlabel)
    ax.invert_yaxis()
    ax.grid(axis='x')


def q1_diagnosis(r, o, p):
    chosen = pd.read_csv(r/'q1_sensory_and_acetaldehyde.csv')
    refs = ['equal_Blond_and_Pils', 'Blond','Pils_Lager','other_full','strict_ABV_equal_refs']
    subsets = chosen[chosen['reference'].isin(refs)].copy()
    labels = {'equal_Blond_and_Pils':'两参照等权', 'Blond':'Blond', 'Pils_Lager':'Pils/Lager',
              'other_full':'其余全醇', 'strict_ABV_equal_refs':'严格低醇子集'}
    subsets['label'] = subsets['reference'].map(labels)
    d = pd.read_json(r/'q1_summary.json',typ='series')
    groups = pd.read_csv(r/'q1_group_membership.csv')
    low_rough = groups.loc[groups['low'],'tasting_category'].unique()
    matched_full = int((~groups['low'] & groups['tasting_category'].isin(low_rough)).sum())
    fig, axes = plt.subplots(2,2,figsize=(9.1,5.5),layout='constrained')
    ax = axes[0,0]
    keys, counts = ['低/无醇','同粗类全醇','Blond','Pils/Lager'], [d['low'], matched_full, d['Blond'], d['Pils_Lager']]
    ax.barh(keys, counts, color=[BLUE,GREY,TEAL,ORANGE], height=.62)
    for j,n in enumerate(counts): ax.text(n+.4,j,str(n),va='center',fontsize=8)
    ax.set(xlabel='独立酒款',xlim=(0,36))
    ax.invert_yaxis()
    title(ax,'a','参照样本的可用范围')
    for ax, field, label, letter, unit in zip(axes.flat[1:],('body','aftertaste','acetaldehyde_mg_L'),
        ('酒体','余味','校准乙醛'), 'bcd', ('0–6 评分差','0–6 评分差','浓度差（mg/L）'), strict=True):
        part = subsets.set_index('reference').loc[refs].query('field == @field').reset_index()
        if not part['reference'].is_unique:
            raise ValueError(field)
        magnitude_plot(ax,part,[BLUE,TEAL,ORANGE,GREY,PURPLE],unit)
        title(ax,letter,label)
    save(fig,o/'figure_1_diagnosis')
    csv_save(subsets,p/'figure_1_diagnosis.csv')


def q1_modules(r,o,p):
    modules=pd.read_csv(r/'q1_module_effects.csv').query("reference=='equal_Blond_and_Pils'").copy()
    modules['label']=modules['field'].map(MODULES)
    assoc=pd.read_csv(r/'q1_mechanism_associations.csv')
    fig, axes=plt.subplots(1,2,figsize=(9.2,4.6),gridspec_kw={'width_ratios':[1.08,.92]},layout='constrained')
    magnitude_plot(axes[0], modules,[TEAL if x < 0 else ORANGE for x in modules['mean_shift']], '模块分数差（参照标准化）')
    title(axes[0],'a','两参照等权的化学模块偏移')
    part=assoc.pivot(index='module',columns='sensory',values='within_style_spearman').loc[modules['field'],['body','aftertaste']]
    im=axes[1].imshow(part.to_numpy(),cmap='RdBu_r',vmin=-.55,vmax=.55,aspect='auto')
    axes[1].set(xticks=[0,1],xticklabels=['酒体','余味'],yticks=range(len(part)),yticklabels=modules['label'])
    for i in range(len(part)):
        for j in range(2):
            row = assoc[(assoc['module']==part.index[i]) & (assoc['sensory']==part.columns[j])].iloc[0]
            axes[1].text(j,i,f'{row.within_style_spearman:.2f}', ha='center',va='center',fontsize=8,
                         color='white' if abs(row.within_style_spearman)>.39 else 'black',
                         fontweight='bold' if row.bh_q < .1 else 'normal')
    fig.colorbar(im,ax=axes[1],shrink=.67,label='风格内 Spearman ρ')
    title(axes[1],'b','参照组内的感官相关')
    save(fig,o/'figure_2_modules')
    csv_save(modules,p/'figure_2_module_effects.csv')
    csv_save(assoc,p/'figure_2_module_associations.csv')


def robustness(r,o,p):
    full=pd.read_csv(r/'q2_metrics.csv')
    d=full[full['method'].isin(NAMES) & full['mechanism'].eq('mcar')].copy()
    fig,axes=plt.subplots(2,2,figsize=(8.9,6.3))
    fig.subplots_adjust(left=.11,right=.98,bottom=.18,top=.94,wspace=.34,hspace=.48)
    for ax,key,label,l in zip(axes.flat,('style_macro_f1','sensory_mae','proxy_brier','proxy_ap'),
       ('风格宏 F1 ↑','感官 MAE（分） ↓','缺陷代理 Brier ↓','缺陷代理平均精确率 ↑'),'abcd',strict=True):
        for name,g in d.groupby('method'):
            ax.plot(100*g['rate'],g[key],color=COLORS[name],marker=MARKERS[name],markersize=3,
                    lw=2.1 if name=='selected' else 1.08,ls=':' if name=='prior' else '-',label=NAMES[name])
        ax.set(xlabel='新增缺失率（%）',xticks=[0,30,50,70])
        ax.grid(axis='y')
        title(ax,l,label)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncols=5,bbox_to_anchor=(.5,.04),frameon=False)
    save(fig,o/'figure_3_missing')
    csv_save(d,p/'figure_3_missing.csv')


def uncertainty(r,o,p):
    p1=pd.read_csv(r/'q2_metrics.csv').query("method=='selected' and mechanism=='mcar'")
    p2=pd.read_csv(r/'q2_reliability.csv').query("mechanism=='mcar' and rate in (0.0,0.7)")
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.2),layout='constrained')
    ax=axes[0]
    ax.axhline(.90,color=GREY,linewidth=.8,linestyle=':')
    for k,name,c in [('marginal_coverage','按缺失率校准',BLUE),('joint_coverage','40项联合',TEAL),
                    ('cleancal_marginal_coverage','仅干净数据校准',ORANGE),
                    ('marginal_simultaneous_coverage','边际区间同时覆盖40项',PURPLE)]:
        ax.plot(100*p1['rate'],p1[k],marker='o',markersize=3,color=c,label=name,lw=1.2)
    ax.set(xlabel='新增缺失率（%）',xticks=[0,30,50,70],ylim=(.06,1.01),ylabel='覆盖比例')
    ax.legend(frameon=False,loc='center left',fontsize=7)
    title(ax,'a','覆盖与校准场景')
    ax=axes[1]
    for k,name,c in [('marginal_width','各维边际',BLUE),('joint_width','40项联合',TEAL)]:
        ax.plot(100*p1['rate'],p1[k],marker='o',markersize=3,color=c,label=name)
    ax.set(xlabel='新增缺失率（%）',ylabel='平均宽度（分）',xticks=[0,30,50,70])
    ax.legend(frameon=False,loc='center left')
    title(ax,'b','覆盖对应的区间宽度')
    ax=axes[2]
    ax.plot([0,1],[0,1],ls=':',color=GREY,lw=.8)
    for (rate,name),g in p2.groupby(['rate','probability']):
        c=BLUE if rate==0 else ORANGE
        cal=name=='proxy_probability'
        ax.scatter(g['mean_probability'],g['observed_fraction'],s=8+np.sqrt(g['n'])*1.6,
                   color=c if cal else 'white',edgecolor=c,label=f'{rate:.0%} '+('校准' if cal else '原始'),alpha=.8)
    ax.set(xlabel='平均预测概率',ylabel='实际代理发生比例',xlim=(0,1),ylim=(0,1))
    ax.legend(loc='lower right',frameon=False,fontsize=7)
    title(ax,'c','代理风险可靠度')
    save(fig,o/'figure_4_uncertainty')
    csv_save(p1,p/'figure_4_intervals.csv')
    csv_save(p2,p/'figure_4_reliability.csv')


def ablations(r,o,p):
    d=pd.read_csv(r/'q2_paired_contrasts.csv')
    keep=d['mechanism'].eq('mcar') & d['measure'].eq('sensory_absolute_error') &          d['candidate'].add('/'+d['control']).isin(['graph/independent','graph/shuffled_graph','joint_graph/graph','trees/independent'])
    d=d[keep].copy()
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.6),layout='constrained')
    ax=axes[0]
    spec=[('graph','independent',TEAL,'图修复－独立'),('graph','shuffled_graph',BLUE,'实图－乱图'),
          ('joint_graph','graph',ORANGE,'联合图－独立图'),('trees','independent',PURPLE,'树－独立')]
    for a,b,c,label in spec:
        g=d[d['candidate'].eq(a)&d['control'].eq(b)]
        ax.errorbar(100*g['rate'],g['difference'],yerr=np.vstack([g['difference']-g['lo95'],g['hi95']-g['difference']]),
                    lw=.9,marker='o',ms=3,capsize=2,color=c,label=label)
    ax.axhline(0,color=GREY,linestyle=':',linewidth=.8)
    ax.set(xlabel='新增缺失率（%）',ylabel='感官 MAE 差（分）',xticks=[0,30,50,70])
    ax.legend(frameon=False,fontsize=7)
    title(ax,'a','配对消融与酒款重抽区间')
    ax=axes[1]
    ext=pd.read_csv(r/'extensions_metrics.csv').query("mechanism=='mcar'").copy()
    for key,c,label in [('prior_risk',GREY,'发生率基线'),('residual_empirical',ORANGE,'联合残差分布'),
                        ('mask_weighted_graph_tree',TEAL,'残差与先验等权'),('trees',PURPLE,'直接树分类')]:
        g=ext[ext['method'].eq(key)]
        ax.plot(100*g['rate'],g['proxy_brier'],lw=1.2,marker='o',ms=3,color=c,label=label)
    ax.set(xlabel='新增缺失率（%）',ylabel='Brier 分数（越低越好）',xticks=[0,30,50,70])
    title(ax,'b','风险扩展研究')
    ax.legend(frameon=False,fontsize=7)
    save(fig,o/'figure_5_ablations')
    csv_save(d,p/'figure_5_paired.csv')
    csv_save(ext,p/'figure_5_extensions.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=PROJECT/'results')
    parser.add_argument('--figures',type=Path,default=PROJECT/'figures')
    args=parser.parse_args()
    args.figures.mkdir(exist_ok=True,parents=True)
    p=args.figures/'data'
    p.mkdir(exist_ok=True)
    set_theme()
    for fn in (q1_diagnosis,q1_modules,robustness,uncertainty,ablations):
        fn(args.results,args.figures,p)


if __name__=='__main__':
    main()

