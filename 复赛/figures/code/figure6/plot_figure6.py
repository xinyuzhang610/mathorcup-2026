"""ModelViz 09_REL_017 (draw_joint_plot: group regplot + marginal KDE, scheme 12 adapted)
and 09_REL_001 (horizontal coefficient dot layout + zero line + group background),
modified to preserve true bootstrap intervals and display 3 groups per endpoint.
Sources: https://github.com/hrdZhu/modelviz-skill/tree/main/templates/09_REL_relationship_correlation
09_REL_017 blob 4b45d7f553497989b09cf4e18a387a0d13ba9b65; 09_REL_001 blob 1ee767f14b708e2fb892d267d217225332e12f64.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde, spearmanr
P=Path(__file__).resolve().parent
sns.set_style('ticks')
plt.rcParams.update({
    'font.family':'sans-serif',
    'font.sans-serif':['Noto Sans CJK SC','Microsoft YaHei','Noto Sans CJK JP','DejaVu Sans'],
    'font.size':12, 'axes.labelsize':13, 'xtick.labelsize':12, 'ytick.labelsize':12,
    'axes.unicode_minus':False, 'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'path',
    'axes.edgecolor':'#566269','axes.linewidth':.8,'xtick.color':'#424d53','ytick.color':'#424d53',
    'text.color':'#27343b','axes.labelcolor':'#27343b','figure.facecolor':'white',
})
# Template 09_REL_017 scheme 12 teal/brown, muted to match manuscript.
colors={'BEER':'#28848b','NABLAB':'#c66a4e','all':'#384b67'}
markers={'BEER':'o','NABLAB':'^','all':'D'}
labels={'BEER':'普通啤酒','NABLAB':'无醇及低醇','all':'全样本'}
df=pd.read_csv(P/'figure6_body_ranks.csv'); ranks=pd.read_csv(P/'figure6_external_rank.csv')
assert len(df)==174 and len(ranks)==15 and ((ranks.lo<=ranks.rho)&(ranks.rho<=ranks.hi)).all()
fig=plt.figure(figsize=(13.0,5.6),dpi=180)
outer=fig.add_gridspec(1,2,width_ratios=[1.06,1],left=.075,right=.977,bottom=.12,top=.82,wspace=.34)
# Same joint/marginal ratio as ModelViz JointGrid (4:1), nested so panel b aligns.
sub=outer[0].subgridspec(2,2,width_ratios=[4,1],height_ratios=[1,4],wspace=.07,hspace=.08)
ax=fig.add_subplot(sub[1,0]); top=fig.add_subplot(sub[0,0],sharex=ax); right=fig.add_subplot(sub[1,1],sharey=ax)
# Identity line is descriptive agreement in pooled rank only, not score calibration.
ax.plot([0,1],[0,1],ls='--',lw=1.0,color='#9aa4ac',zorder=1)
grid=np.linspace(0,1,501)
def density(values):
    # KDE constrained to visible rank domain and normalized independently per group.
    f=gaussian_kde(values)(grid)
    return f/np.trapezoid(f,grid)
for group in ['BEER','NABLAB']:
    d=df[df.group==group]; c=colors[group]
    x=d.prediction_relative_rank.to_numpy(); y=d.observed_relative_rank.to_numpy()
    # Original template uses sns.regplot with group-specific scatter and regression.
    sns.regplot(data=d,x='prediction_relative_rank',y='observed_relative_rank',ax=ax,color=c,marker=markers[group],scatter_kws={'s':21 if group=='BEER' else 31,'alpha':.75,'edgecolor':'white','linewidths':.35,'zorder':3},line_kws={'linewidth':1.6,'zorder':4},truncate=True,ci=None)
    fx=density(x); fy=density(y)
    top.fill_between(grid,0,fx,color=c,alpha=.23);top.plot(grid,fx,color=c,lw=1.2)
    right.fill_betweenx(grid,0,fy,color=c,alpha=.23);right.plot(fy,grid,color=c,lw=1.2)
ax.set(xlim=(-.015,1.015),ylim=(-.015,1.015),xlabel='酒体预测相对秩',ylabel='酒体实测相对秩')
ax.set_xticks(np.linspace(0,1,6));ax.set_yticks(np.linspace(0,1,6));ax.grid(alpha=.14,linewidth=.6,zorder=0)
for a in [top,right]:
    a.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
    for s in a.spines.values():s.set_visible(False)
top.set_ylim(0,None);right.set_xlim(0,None)
ax.spines[['top','right']].set_visible(False)
# Forest adapted from 09_REL_001: signed x, categorical y, block background, zero line.
fax=fig.add_subplot(outer[1]); ffields=['alcohol','body','sweetness','F_esters_all','dms']; fnames=['酒精感','酒体','甜味','酯味','DMS']
for i in range(5):
    if i%2==0: fax.axhspan(i-.47,i+.47,color='#f2f5f6',zorder=0)
    fax.axhline(i+.5,color='#dce2e5',lw=.5,zorder=0)
fax.axvline(0,color='#8d989f',ls='--',lw=1.0,zorder=1)
for g,offset in [('all',-.23),('BEER',0),('NABLAB',.23)]:
    for i,field in enumerate(ffields):
        v=ranks[(ranks.field==field)&(ranks.group==g)].iloc[0];y=i+offset
        fax.errorbar(v.rho,y,xerr=[[v.rho-v.lo],[v.hi-v.rho]],fmt=markers[g],color=colors[g],markersize=5.3,markeredgecolor='white',markeredgewidth=.6,elinewidth=1.4,capsize=2.7,capthick=1.1,zorder=3)
fax.set(yticks=np.arange(5),yticklabels=fnames,ylim=(4.55,-.55),xlim=(-.5,1.03),xlabel='Spearman ρ 及 95% 重抽区间')
fax.set_xticks([-.4,-.2,0,.2,.4,.6,.8,1]);fax.grid(axis='x',alpha=.18,linewidth=.6);fax.set_axisbelow(True);fax.tick_params(axis='y',length=0,pad=8);fax.spines[['top','right','left']].set_visible(False)
# Panel headings and legends separate from points (avoid overlap at print size).
fig.text(.075,.947,'(a) 酒体排序与边缘密度',fontsize=15,weight='bold',va='center')
fig.text(.55,.947,'(b) 五项感官指标的分组外部验证',fontsize=15,weight='bold',va='center')
for x,g in zip((.075,.306),('BEER','NABLAB'),strict=True):
    v=ranks[(ranks.field=='body')&(ranks.group==g)].iloc[0]
    fig.text(x,.883,f'{"●" if g=="BEER" else "▲"} {labels[g]}  n={v.n}  ρ={v.rho:.3f}',fontsize=11.2,color=colors[g],va='center')
handles=[Line2D([0],[0],marker=markers[g],color=colors[g],lw=1.3,markersize=5.8,label=labels[g]) for g in ['all','BEER','NABLAB']]
fax.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,1.043),frameon=False,ncol=3,fontsize=11.2,borderaxespad=0,columnspacing=.9,handlelength=1.5)
for ext in ['png','svg','pdf']:
    fig.savefig(P/f'figure6_optimized.{ext}',dpi=400 if ext=='png' else None,facecolor='white')
plt.close(fig)
