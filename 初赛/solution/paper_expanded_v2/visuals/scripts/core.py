from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
import json
import prior
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parents[1]/'figures'; A=R/'optimization_cross_style_final/analysis'; T=R/'tables'; AR=R/'artifacts'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],'axes.unicode_minus':False,'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=['#2878a0','#c8784a','#4c9176']; M=['o','s','^']; METHODS=['A_sparse_copula','B_conditional_ot','C_legacy_sparse']
def save(fig,n):
 from export_style import save_figure
 O.mkdir(exist_ok=True)
 save_figure(fig, O/f'figure{n:02}')
 plt.close(fig)
def old(n,k):
 prior.OUT=O
 def write(fig,_):save(fig,n)
 prior.save=write
 getattr(prior,f'figure{k:02}')()
def label(axs):
 for i,ax in enumerate(np.array(axs,dtype=object).flat):ax.text(-.12,1.045,chr(97+i),transform=ax.transAxes,weight='bold',va='bottom',ha='left',fontsize=9)
def box(ax,x,y,w,h,s,c='#eef4f5'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.08',fc=c,ec='#597179',lw=.8)); ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=8.5)
def arr(ax,p,q):ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,color='#51666b',lw=.8))
def diagram(n):
 fig,ax=plt.subplots(figsize=(6.3,4.5));ax.axis('off');ax.set(xlim=(0,12),ylim=(0,8))
 if n==1:
  fig.set_size_inches(8.1,6.55);ax.set(xlim=(0,100),ylim=(0,80));ax.axis('off')
  def rect(x,y,w,h,fc,ec,lw=.9,ls='-',radius=.65):
   ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=.02,rounding_size={radius}',fc=fc,ec=ec,lw=lw,ls=ls))
  def txt(x,y,t,size=8.2,c='#344955',weight='normal',ha='center',va='center'):
   ax.text(x,y,t,ha=ha,va=va,fontsize=size,color=c,fontweight=weight,linespacing=1.06)
  def node(x,y,w,h,t,c):
   rect(x,y,w,h,'white',c,.85,radius=.65);txt(x+w/2,y+h/2,t,8.0,'#343434')
  def section(x,y,w,h,fc,ec):rect(x,y,w,h,fc,ec,1,'--',.0)
  def flow(p,q,c='#778f99',lw=.8):ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,color=c,lw=lw))
  def elbow(points,c,lw=1,arrow=True):
   ax.plot([p[0] for p in points],[p[1] for p in points],color=c,lw=lw,solid_capstyle='butt')
   if arrow:flow(points[-2],points[-1],c,lw)
  rect(1,1,98,78,'white','#b8b8b8',1.2,radius=.35);txt(50,76.4,'啤酒风味研究技术路线',10.2,'#222222','bold')
  rect(5,66.8,90,6.9,'#f2f5f5','#aeb9bc',.7,'--',.5);txt(6.3,71.0,'数据校核',8.8,'#45606b','bold',ha='left')
  for x,t in [(17,'化学谱与品评对齐'),(36.2,'缺失及删失'),(55.4,'风格与样本'),(74.6,'数据拆分与口径')]:node(x,68.2,17.6,3.6,t,'#92a9b1')
  blue='#197ab5';orange='#e87931';gold='#c99918';green='#78a764'
  section(5,32.0,43.3,32.7,'#97b9d9',blue);section(50.2,32,43.8,32.7,'#f5c4aa',orange)
  txt(6.5,62.8,'问题 1',9.0,'#315e80','bold',ha='left');txt(6.5,59.4,'感官预测',8.2,'#315e80',ha='left')
  rect(6.2,37.6,11.2,18,'none',blue,.75,'--',.5);txt(11.8,53.6,'验证与稳健性',7.6,'#315e80')
  node(6.8,46.2,10,4.7,'三折 OOF\n预测评估',blue);node(6.8,38.4,10,4.7,'扰动与权重\n敏感性',blue)
  for y,t in [(57.0,'训练折缺失处理与标准化'),(50.2,'岭回归  PLS  ExtraTrees\nGBR  CatBoost'),(43.8,'收缩凸集成'),(37.1,'连续预测  0–6 等级  区间')]:node(18.6,y,27.6,4.4,t,blue)
  for y in [57,50.2,43.8]:flow((32.4,y),(32.4,y-2),blue)
  elbow([(18.6,52.4),(18.0,52.4),(18.0,48.55),(16.8,48.55)],blue,.7);elbow([(18.6,46),(18.0,46),(18.0,40.75),(16.8,40.75)],blue,.7)
  txt(51.7,62.8,'问题 2',9.0,'#a45f36','bold',ha='left');txt(51.7,59.4,'关键物质\n关联',8.2,'#a45f36',ha='left')
  rect(84.2,37.6,8.7,18,'none',orange,.75,'--',.45);txt(88.55,53.8,'分协议审计',7.4,'#a45f36')
  node(84.8,46.5,7.5,4.5,'CSS\nMCR',orange);node(84.8,38.7,7.5,4.5,'折外保真\n风格混杂',orange)
  for y,t in [(57,'signed Spearman 网络'),(50.2,'TOM 与模块'),(43.8,'217 化合物\n60 次候选稳定性'),(37.1,'50 个目标各 3 项')]:node(62.5,y,21.1,4.4,t,orange)
  for y in [57,50.2,43.8]:flow((73.05,y),(73.05,y-2),orange)
  elbow([(83.6,52.4),(83.95,52.4),(83.95,48.75),(84.8,48.75)],orange,.7);elbow([(83.6,46),(83.95,46),(83.95,40.95),(84.8,40.95)],orange,.7)
  flow((26.5,66.8),(26.5,64.7));flow((72.5,66.8),(72.5,64.7))
  section(5,6.7,15.1,21.5,'#cde2c4',green);txt(12.55,26.0,'阶段成果汇总',8.5,'#538446','bold')
  for y,t in [(20.8,'感官预测\n0–6 等级与区间'),(15.7,'关键物质关联\n50 目标 Top-3'),(10.6,'风格生成\n选择固定端点')]:node(6.1,y,12.9,4.3,t,green)
  section(22.2,3.3,71.8,24.9,'#ffe69a',gold);txt(23.4,26.4,'问题 3',9,'#987b2d','bold',ha='left');txt(23.4,23.8,'风格生成与设计',8.2,'#a18434',ha='left')
  rect(23.4,5.4,14.2,16.4,'none',gold,.7,'--',.45);txt(30.5,20.4,'条件生成与检验',7.6,'#a18434','bold')
  node(24.3,14.0,12.4,4.5,'条件 Copula',gold);node(24.3,6.8,12.4,4.8,'生成与\n分布检验',gold);flow((30.5,14),(30.5,11.6),gold)
  rect(38.5,5.4,30,16.4,'none',gold,.7,'--',.45);txt(53.5,20.4,'三种候选生成策略',7.6,'#a18434','bold')
  for x,t in [(39.5,'A 稀疏\nCopula'),(49.1,'B 条件 OT'),(58.7,'C 三方向')]:node(x,13.5,8.5,4.8,t,gold)
  node(39.6,7,27.8,4.6,'600 评分：1 源点  599 候选\n严格缺陷约束与可信域',gold)
  ax.plot([43.75,62.95],[12.6,12.6],color=gold,lw=.7)
  for x in [43.75,53.35,62.95]:ax.plot([x,x],[13.5,12.6],color=gold,lw=.7)
  flow((53.35,12.6),(53.35,11.6),gold)
  rect(69.4,9.2,22.8,12.8,'none',gold,.7,'--',.45);txt(80.8,20.5,'跨风格检验与风格审计',7.6,'#a18434','bold')
  for y,t in [(16.0,'逐酒与跨风格'),(12.5,'两种子与幅度'),(9.0,'风格审计')]:node(70.7,y,20.1,2.7,t,gold)
  node(69.8,4.5,21.8,3.2,'选择固定端点',gold)
  elbow([(67.4,9.3),(68.6,9.3),(68.6,6.1),(69.8,6.1)],gold,.8)
  elbow([(91.6,6.1),(92.8,6.1),(92.8,17.35),(90.8,17.35)],gold,.8);flow((92.8,13.85),(90.8,13.85),gold);flow((92.8,10.35),(90.8,10.35),gold)
  elbow([(33.3,32),(33.3,30.7),(53.2,30.7),(53.2,28.2)],'#9abed9',3.0);ax.text(45.6,31.1,'感官代理',ha='center',va='center',fontsize=7.3,color='#527fa1',bbox={'facecolor':'white','edgecolor':'none','pad':.4})
  elbow([(72.8,32),(72.8,30.0),(80.8,30.0),(80.8,28.2)],'#edb38f',3.0);ax.text(78.6,30.55,'关联解释',ha='center',va='center',fontsize=7.3,color='#a45f36',bbox={'facecolor':'white','edgecolor':'none','pad':.4})
 elif n==4:
  for y,t in [(7,'外层拆分：训练 / 测试'),(5.7,'训练折：缺失处理与标准化'),(4.4,'内层比较并学习集成权重'),(3.1,'训练候选模型与校准区间'),(1.8,'外折预测与等级映射'),(.5,'汇总 OOF 误差与覆盖')]:box(ax,3.2,y,5.6,.8,t); 
  for y in [7,5.7,4.4,3.1,1.8]:arr(ax,(6,y),(6,y-.5))
 else:
  for x,t in [(0.3,'A 稀疏\nCopula'),(4.3,'B 条件 OT'),(8.3,'C 原始空间')]:box(ax,x,6.6,3.3,.8,t)
  box(ax,3.5,5.2,5, .8,'每源 600：1 源点 + 599 候选');
  for x in [1.95,5.95,9.95]:arr(ax,(x,6.6),(6,6))
  box(ax,3.5,3.9,5,.8,'候选预测与移动量计算');arr(ax,(6,5.2),(6,4.7))
  ax.add_patch(Polygon([[6,3.75],[8,3.05],[6,2.35],[4,3.05]],closed=True,fc='#fff8e8',ec='#9c875c'));ax.text(6,3.05,'严格代理、可信域\n与距离改善？',ha='center',va='center',fontsize=8);arr(ax,(6,3.9),(6,3.75));box(ax,2,.6,3.5,.8,'否：保留源点');box(ax,7,.6,3.5,.8,'是：选择可行端点');arr(ax,(5.2,2.7),(3.75,1.4));arr(ax,(6.8,2.7),(8.75,1.4))
 save(fig,n)
def ecdf(ax, values, color):
 v=np.sort(np.asarray(values)[np.isfinite(values)]);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=color,lw=1.4);ax.set_ylim(0,1.03)
def distribution(ax, values, color, pos=1):
 v=np.asarray(values);v=v[np.isfinite(v)];parts=ax.violinplot(v,positions=[pos],vert=False,widths=.65,showextrema=False)
 for body in parts['bodies']:body.set(facecolor=color,edgecolor=color,alpha=.22)
 ax.boxplot(v,positions=[pos],vert=False,widths=.16,patch_artist=True,showfliers=False,boxprops={'facecolor':'white','edgecolor':color,'linewidth':.8},medianprops={'color':color,'linewidth':1.1},whiskerprops={'color':color,'linewidth':.8},capprops={'color':color,'linewidth':.8})
 ax.scatter(v,np.full(len(v),pos-.33),s=8,c=color,alpha=.55,linewidths=0)
def fig02():
 z=np.load(AR/'data_bundle.npz');X=z['X_raw'];y=z['y_raw'];g=z['y_grade'];miss=np.isnan(X);fig,axs=plt.subplots(3,3,figsize=(7.2,6.1));fig.subplots_adjust(left=.12,right=.97,bottom=.10,top=.95,wspace=.58,hspace=.65);a=axs.flat
 counts=np.bincount(miss.sum(1));xx=np.flatnonzero(counts);a[0].vlines(xx,0,counts[xx],color='#71849b',lw=1);a[0].scatter(xx,counts[xx],c='#725c91',s=22);a[0].set(xlabel='每酒缺失字段数',ylabel='啤酒数');a[0].set_xticks(xx)
 ecdf(a[1],np.isfinite(X).mean(0),'#318d91');a[1].set(xlabel='字段观测比例',ylabel='累计比例')
 rows=np.flatnonzero(miss.any(1));cols=np.flatnonzero(miss.any(0));rr,cc=np.where(miss[np.ix_(rows,cols)]);a[2].scatter(cc,rr,s=6,c='#a64f69',marker='s');a[2].set(xlim=(-.7,len(cols)-.3),ylim=(len(rows)-.5,-.5),xlabel='有缺失的 9 个字段',ylabel='有缺失的 63 瓶酒',title='全部 73 个缺失位置');a[2].set_xticks([0,4,8],[1,5,9]);a[2].set_yticks([0,30,62],[1,31,63])
 a[3].hist(y.ravel(),bins=20,color='#71849b',edgecolor='white',lw=.3);a[3].set(xlabel='原始属性均值',ylabel='酒—属性格数')
 count=np.bincount(g.ravel(),minlength=7);a[4].vlines(range(7),0,count/count.sum(),color='#b07b46',lw=1);a[4].scatter(range(7),count/count.sum(),s=18,c='#b07b46');a[4].set(xlabel='均值共识等级',ylabel='比例');a[4].set_xticks(range(7))
 st=pd.Series(z['styles']).value_counts();st=pd.concat([st.head(5),pd.Series({'其他':st.iloc[5:].sum()})]).sort_values(ascending=False);a[5].scatter(st.values,range(len(st)),s=25,c='#a64f69');a[5].set_yticks(range(len(st)),st.index);a[5].invert_yaxis();a[5].set(xlabel='啤酒数')
 a[6].boxplot(np.nanmean(y,axis=1),vert=False,widths=.35,patch_artist=True,boxprops={'facecolor':'#b8d6cf'},medianprops={'color':'#394c58'},flierprops={'markersize':2});a[6].set(xlabel='每酒平均评分',yticks=[],title='250 瓶酒')
 ecdf(a[7],np.nanmean(y,axis=0),'#725c91');a[7].set(xlabel='各属性平均评分',ylabel='累计比例',title='50 个属性')
 sup=pd.read_csv(T/'raw_beer_rating_support.csv');xy=sup.groupby(['unique_tasters','rating_rows']).size().reset_index(name='n');a[8].scatter(xy.unique_tasters,xy.rating_rows,s=10+xy.n*1.5,alpha=.65,color='#318d91',edgecolors='white',linewidths=.3);a[8].set(xlabel='独立品评人数',ylabel='品评记录数',title='点面积反映啤酒数');label(axs);save(fig,2)

def fig03():
 z=np.load(AR/'data_bundle.npz');x=z['X_raw'];y=z['y_z'];fig,axs=plt.subplots(2,2,figsize=(6.3,4.4),layout='constrained');a=axs.flat
 im=a[0].imshow(np.corrcoef(y.T),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');fig.colorbar(im,ax=a[0],label='Pearson r');a[0].set(xlabel='属性',ylabel='属性',title='标准化评分相关')
 a[1].hist(np.std(z['y_raw'],axis=0),bins=15,color=C[0]);a[1].set(xlabel='属性评分标准差',ylabel='属性数')
 sup=pd.read_csv(T/'raw_beer_rating_support.csv');a[2].scatter(sup.unique_tasters,sup.rating_rows,s=12,alpha=.5,color=C[1]);a[2].set(xlabel='独立品评人数',ylabel='品评记录数')
 a[3].hist(np.mean(z['y_raw']==0,axis=0),bins=15,color=C[2]);a[3].set(xlabel='属性均值为零的啤酒比例',ylabel='属性数');label(axs);save(fig,3)
def fig05():
 d=pd.read_csv(T/'q1_model_comparison.csv').sort_values('r2_macro');d['display']=d.model.replace({'Nature_GBR':'浅层GBR','Adaptive_ensemble':'集成','CatBoost_network':'网络CatBoost'});z=np.load(AR/'q1_outer_predictions.npz');t=z['truth'][:,:50];p=z['Adaptive_ensemble'][:,:50];r=1-((t-p)**2).sum(0)/((t-t.mean(0))**2).sum(0);ma=np.abs(t-p).mean(0)
 fig,axs=plt.subplots(2,2,figsize=(6.8,5.1));fig.subplots_adjust(left=.24,right=.96,bottom=.12,top=.94,wspace=.48,hspace=.60);a=axs.flat
 yy=np.arange(len(d));a[0].scatter(d.r2_macro,yy,s=21,c='#725c91');a[0].axvline(0,c='.65',lw=.7);a[0].set_xscale('symlog',linthresh=.1);a[0].set_xlim(-2.3,.65);
 for y0,v in zip(yy,d.r2_macro): a[0].annotate(f'{v:.3f}',(v,y0),xytext=(4,0),textcoords='offset points',va='center',fontsize=6.5)
 a[0].set_yticks(yy,d.display);a[0].set(xlabel='宏平均 R²（对称对数轴）');a[0].grid(axis='x',alpha=.16)
 d=d.sort_values('mae_macro');yy=np.arange(len(d));a[1].hlines(yy,0,d.mae_macro,color='#c5b4a4',lw=.8);a[1].scatter(d.mae_macro,yy,s=21,c='#b07b46');a[1].set_yticks(yy,d.display);a[1].set(xlabel='宏平均 MAE');a[1].grid(axis='x',alpha=.16)
 distribution(a[2],r,'#318d91');a[2].set(xlabel='逐属性 R²',yticks=[],title='50 个属性');a[3].scatter(r,ma,s=15,color=C[0]);a[3].set(xlabel='逐属性 R²',ylabel='逐属性 MAE');label(axs);save(fig,5)

def fig06():
 z=np.load(AR/'q1_outer_predictions.npz');d=np.load(AR/'data_bundle.npz');t=z['truth'];p=z['Adaptive_ensemble'];names=list(d['target_names']); chosen=['A_malt_all','F_hops_all','bitternes','acidity','dms','overall'];r=1-((t[:,:50]-p[:,:50])**2).sum(0)/((t[:,:50]-t[:,:50].mean(0))**2).sum(0)
 for j in np.argsort(r)[[10,25,40]]:
  if names[j] not in chosen:chosen.append(names[j])
 for name in names:
  if len(chosen)>=9:break
  if name not in chosen:chosen.append(name)
 fig,axs=plt.subplots(3,3,figsize=(6.3,5.4),layout='constrained')
 for ax,name in zip(axs.flat,chosen):
  j=names.index(name);ax.scatter(t[:,j],p[:,j],s=7,alpha=.45,c=C[0]);lo=min(t[:,j].min(),p[:,j].min());hi=max(t[:,j].max(),p[:,j].max());ax.plot([lo,hi],[lo,hi],':',c='0.4');ax.set_title(f'{name}  R²={r[j]:.2f}');ax.set(xlabel='实测 z',ylabel='预测 z')
 label(axs);save(fig,6)
def fig07():
 z=np.load(AR/'q1_outer_predictions.npz'); t=z['truth'];p=z['Adaptive_ensemble'];a=np.clip(np.floor(t[:,50:]+.5),0,6).astype(int);raw=np.clip(p[:,50:],0,6).copy();
 for start in [0,5,10,15,20,25]:raw[:,start+1:start+5]=np.minimum(raw[:,start+1:start+5],raw[:,start,None])
 b=np.floor(raw+.5).astype(int);cm=np.zeros((7,7))
 for i,j in zip(a.ravel(),b.ravel()):cm[i,j]+=1
 fig,axs=plt.subplots(2,2,figsize=(6.3,4.7));fig.subplots_adjust(left=.14,right=.96,bottom=.13,top=.93,wspace=.46,hspace=.80);x=axs.flat;im=x[0].imshow(cm/np.maximum(cm.sum(1,keepdims=True),1),vmin=0,vmax=1,cmap='Blues',aspect='auto');x[0].set(xlabel='预测等级',ylabel='实测等级',title='逐行比例');cb=fig.colorbar(im,cax=fig.add_axes([.22,.475,.18,.012]),orientation='horizontal');cb.set_ticks([0,1]);cb.ax.tick_params(labelsize=7,pad=1);cb.ax.text(-.08,.5,'行比例',transform=cb.ax.transAxes,ha='right',va='center',fontsize=8);x[1].bar(np.arange(7)-.18,np.bincount(a.ravel(),minlength=7)/a.size,.36,label='实测');x[1].bar(np.arange(7)+.18,np.bincount(b.ravel(),minlength=7)/b.size,.36,label='预测');x[1].set(xlabel='等级',ylabel='比例');x[1].legend(frameon=False);cov=((t>=z['lower'])&(t<=z['upper'])).mean(0);wid=(z['upper']-z['lower']).mean(0);x[2].scatter(wid[:50],cov[:50],s=15,c=C[0]);x[2].axhline(.95,ls='--',c=C[1]);x[2].set(xlabel='平均区间宽度',ylabel='外折覆盖率',ylim=(0,1.02));x[3].hist(cov[:50],bins=np.linspace(0,1,11),color=C[2]);x[3].axvline(.95,ls='--',c=C[1]);x[3].set(xlabel='外折覆盖率',ylabel='属性数');label(axs);save(fig,7)
def fig08():
 st=pd.read_csv(T/'q1_stress_tests.csv'); la=pd.read_csv(T/'q1_sensitivity_lambda.csv');print('LAMBDA',la.columns.tolist());fig,axs=plt.subplots(2,2,figsize=(6.3,4.5),layout='constrained')
 for ax,kind,title in zip(axs.flat,['random_missing','block_missing','measurement_noise'],['随机缺失','整组缺失','测量噪声']):
  d=st[st.kind==kind].groupby('level').r2_macro.agg(['mean','std']);ax.plot(d.index,d['mean'],'o-',color=C[0]);ax.fill_between(d.index,d['mean']-d['std'].fillna(0),d['mean']+d['std'].fillna(0),color=C[0],alpha=.15);ax.set(title=title,xlabel='扰动水平',ylabel='宏平均 R²')
 ax=axs.flat[3]; cols=la.select_dtypes('number').columns.tolist(); print(la.head().to_string());
 for fold,g in la.groupby('fold'):
  if fold != 'OOF_all':ax.plot(g.lambda_target,g.z_macro_r2,'o-',label=f'折 {int(fold)+1}');
 ax.set(xlabel='收缩权重 λ',ylabel='宏平均 R²',title='权重敏感性');ax.legend(frameon=False,fontsize=7)
 label(axs);save(fig,8)
def fig10():
 p=R/'optimization_v4/q2/rank_screen';s=pd.read_csv(p/'stability.csv');m=pd.read_csv(p/'outer_metrics.csv');f=pd.read_csv(p/'full_top3.csv');s=s[s.method=='marginal_spearman'];m=m[(m.method=='marginal_spearman')&(m.adjustment=='plus_style')];f=f[f.method=='marginal_spearman'];d=s.merge(m,on=['method','target']);fig,axs=plt.subplots(2,2,figsize=(6.3,4.5),layout='constrained');a=axs.flat;ecdf(a[0],s.jaccard,'#725c91');a[0].set(xlabel='Top-3 Jaccard',ylabel='累计比例');distribution(a[1],f.selection_frequency,'#b07b46');a[1].set(xlabel='实体选择频率',yticks=[],title='150 个 Top-3 项');a[2].scatter(d.jaccard,d.incremental_skill,s=15,c=C[2]);a[2].axhline(0,c='0.5',lw=.7);a[2].set(xlabel='Jaccard',ylabel='相对风格基线技能');ecdf(a[3],m.incremental_skill,'#71849b');a[3].axvline(0,c='0.5');a[3].set(xlabel='相对风格基线技能',ylabel='累计比例');label(axs);save(fig,10)
def fig11():
 v=R/'optimization_v4/q2/rank_screen';d=pd.read_csv(v/'outer_metrics.csv');d=d[d.method=='marginal_spearman'];p=d.pivot(index='target',columns='adjustment',values='r2');print('ADJUST',p.columns.tolist());fig,axs=plt.subplots(2,2,figsize=(6.3,4.4),layout='constrained');a=axs.flat
 ecdf(a[0],p['chemical_only'],'#725c91');a[0].axvline(0,c='0.5');a[0].set(xlabel='外折 R²',ylabel='累计比例',title='仅化学字段')
 distribution(a[1],p['plus_style'],'#b07b46');a[1].axvline(0,c='0.5');a[1].set(xlabel='外折 R²',yticks=[],title='加入风格')
 for pos,col,color in [(1,'chemical_only','#725c91'),(2,'plus_style','#b07b46')]:distribution(a[2],d.loc[d.adjustment==col,'incremental_skill'].dropna(),color,pos)
 a[2].axvline(0,c='0.5');a[2].set_yticks([1,2],['仅化学字段','加入风格']);a[2].set(xlabel='相对风格基线技能',title='增量技能（按调整方案）')
 if len(p.columns)>=2:a[3].scatter(p.iloc[:,0],p.iloc[:,1],s=16,color=C[0]);lo=min(p.iloc[:,0].min(),p.iloc[:,1].min());hi=max(p.iloc[:,0].max(),p.iloc[:,1].max());a[3].plot([lo,hi],[lo,hi],':',c='0.5');a[3].set(xlabel='仅化学字段 R²',ylabel='加入风格 R²')
 label(axs);save(fig,11)
def per(n,metric):
 d=pd.read_csv(A/'per_source_results.csv');pairs=list(dict.fromkeys(d.pair));fig,axs=plt.subplots(2,2,figsize=(6.3,4.8),layout='constrained')
 for ax,pair in zip(axs.flat,pairs):
  sub=d[d.pair==pair]; ids=sorted(sub.beer.unique());pos={v:i for i,v in enumerate(ids)}
  for k,m in enumerate(METHODS):
   for h,seed in enumerate(sorted(sub.seed.unique())):
    v=sub[(sub.method==m)&(sub.seed==seed)]; yy=np.array([pos[x] for x in v.beer])+(k-1)*.19+(h-.5)*.07;ax.scatter(v[metric],yy,s=15,marker=['o','s'][h],c=C[k],alpha=.8)
  ax.axvline(0,color='.5',lw=.6);ax.set_yticks(range(len(ids)),ids);ax.invert_yaxis();ax.set_title(pair);ax.set(xlabel='相对距离改善' if metric=='relative_distance_gain' else '风格判别得分变化',ylabel='源酒编号')
 fig.legend(handles=[Line2D([],[],marker='o',color=C[k],ls='',label='ABC'[k]) for k in range(3)]+[Line2D([],[],marker=m,color='0.3',ls='',label=str(s)) for m,s in zip(['o','s'],sorted(d.seed.unique()))],ncol=5,fontsize=8,frameon=False,loc='outside lower center');
 label(axs)
 save(fig,n)
def fig19():
 d=pd.read_csv(A/'method_comparison.csv');e=pd.read_csv(A/'measurement_subset_sensitivity.csv');fig,axs=plt.subplots(2,2,figsize=(6.3,4.8),layout='constrained');a=axs.flat;d=d[(d.source=='Pils/Lager')&(d.target=='Tripel')];cols=['fixed_endpoint_maxscale_le_1','fixed_endpoint_maxscale_le_3','fixed_endpoint_maxscale_le_5','fixed_endpoint_maxscale_le_10']
 for h,seed in enumerate(sorted(d.seed.unique())):
  for k,m in enumerate(METHODS):
   v=d[(d.seed==seed)&(d.method==m)].iloc[0];a[h].plot([1,3,5,10],v[cols].to_numpy(float)/v.n_sources,marker=M[k],color=C[k],label='ABC'[k])
  a[h].set(title=str(seed),xlabel='固定端点最大变化阈值',ylabel='保留比例',ylim=(0,1));a[h].set_xticks([1,3,5,10])
 a[0].legend(frameon=False,ncol=3);v=e[(e.source=='Pils/Lager')&(e.target=='Tripel') & e.subset.isin(['all_sources','diacetyl_observed'])];
 for k,m in enumerate(METHODS):
  for h,seed in enumerate(sorted(v.seed.unique())):
   x=v[(v.method==m)&(v.seed==seed)];xx=x.subset.map({'all_sources':0,'diacetyl_observed':1}).to_numpy()+(k-1)*.10+(h-.5)*.025;a[2].scatter(xx,x.n_target_improving/x.n_sources,s=20,color=C[k],marker=['o','s'][h])
 a[2].set_xticks([0,1],['全源酒 (11)','二乙酰观测 (9)']);a[2].set(ylabel='目标改善比例',ylim=(0,1),title='测量子集敏感性');p=pd.read_csv(A/'per_source_results.csv');
 for k,m in enumerate(METHODS):
  x=p[p.method==m];a[3].scatter(x.runtime_seconds,x.relative_distance_gain,s=10,alpha=.5,color=C[k],label='ABC'[k])
 a[3].set(xlabel='每源运行时间（秒）',ylabel='相对距离改善',title='计算成本');label(axs);save(fig,19)
def fig13():
 old(13,4)
def fig18():
 d=pd.read_csv(A/'active_constraints.csv');d=d[(d.source=='Pils/Lager')&(d.target=='Tripel')&(d.seed==20261028)];g=d.groupby('risk')[['n_violating','n_forward_moving_trusted']].sum();g=g[g.n_forward_moving_trusted>0];g['fraction']=g.n_violating/g.n_forward_moving_trusted;g=g.sort_values('fraction').tail(6)
 base=R/'optimization_cross_style_final/results/Pils_Lager_to_Tripel/seed_20261028';sp=base/'fold_1/beer_209/A_sparse_copula';fp=base/'fold_0/beer_139/A_sparse_copula';meta=json.loads((sp/'metadata.json').read_text(encoding='utf-8'));z=np.load(sp/'arrays.npz');data=np.load(AR/'data_bundle.npz');train=data['X_raw'][meta['train_indices']];med=np.nanmedian(train,axis=0);med=np.where(np.isfinite(med),med,0);train=np.where(np.isfinite(train),train,med);scale=np.maximum(np.quantile(train,.75,axis=0)-np.quantile(train,.25,axis=0),.1*np.std(train,axis=0));scale=np.where(np.isfinite(scale)&(scale>1e-8),scale,1);delta=(z['spectra'][meta['best_candidate_id']]-z['source_filled'])/scale;ci=pd.read_csv(sp/'candidates.csv');assert np.isclose(np.max(np.abs(delta)),ci.loc[ci.candidate_id==meta['best_candidate_id'],'max_scaled_change'].iloc[0]);ix=np.argsort(np.abs(delta))[-5:];fail=pd.read_csv(fp/'candidates.csv');fail=fail[fail.candidate_id>0];vals=[int(fail.movement_pass.sum()),int((fail.movement_pass&fail.strict_proxy).sum()),int((fail.movement_pass&fail.strict_proxy&fail.trust_pass).sum()),int(fail.strict_trust_distance.sum())]
 from matplotlib.patches import Rectangle
 from matplotlib.colors import TwoSlopeNorm
 fig=plt.figure(figsize=(6.7,5.8));grid=fig.add_gridspec(2,2,left=.21,right=.96,bottom=.12,top=.93,hspace=.5,wspace=.55);ax=fig.add_subplot(grid[0,0]);bx=fig.add_subplot(grid[0,1]);cx=fig.add_subplot(grid[1,:]);yy=np.arange(len(g))
 assert g.fraction.between(0,1).all()
 ax.barh(yy,g.fraction,height=.58,color='#9b526c',label='违反')
 ax.barh(yy,1-g.fraction,left=g.fraction,height=.58,color='#e7e4e8',label='未违反')
 for y,value in zip(yy,g.fraction):ax.text(value+.025 if value<.85 else value-.025,y,f'{value:.0%}',ha='left' if value<.85 else 'right',va='center',fontsize=7,color='#222222')
 ax.set_yticks(yy,g.index.str.replace('upper_delta_','上界 ',regex=False).str.replace('raw_delta_','均值 ',regex=False));ax.set(xlim=(0,1),xlabel='候选违反比例');ax.legend(frameon=False,ncol=2,fontsize=7,loc='lower left',bbox_to_anchor=(-.02,1.01))
 bx.set_xlim(0,1);bx.set_ylim(-.5,3.5);bx.axis('off');bx.set_title('源酒 139（共 599 候选）');names=['移动达标','严格代理可行','严格且可信','严格且目标改善'];
 for i,(name,val) in enumerate(zip(names,vals)):
  y=3-i;bx.add_patch(Rectangle((.01,y-.28),.98,.56,fc='#f3f0f6' if val else '#faf8fa',ec='#b8a9c5',lw=.65));bx.text(.045,y,name,va='center',fontsize=8);bx.text(.95,y,str(val),va='center',ha='right',fontsize=9,weight='bold',color='#725c91');
  if i<3:bx.annotate('',xy=(.48,y-.73),xytext=(.48,y-.25),arrowprops={'arrowstyle':'->','color':'#aab4b8','lw':.8})
 cx.set_xlim(0,1);cx.set_ylim(-.65,len(ix)-.15);cx.axis('off');cx.set_title('源酒 209 的主要变化')
 norm=TwoSlopeNorm(vmin=-max(abs(delta[ix])),vcenter=0,vmax=max(abs(delta[ix])))
 for y,j in enumerate(ix):
  value=float(delta[j]);color=plt.get_cmap('BrBG')(norm(value));cx.text(.01,y,z['feature_names'][j],va='center',fontsize=8)
  cx.add_patch(Rectangle((.72,y-.34),.27,.68,fc=color,ec='white',lw=.7));cx.text(.855,y,f'{value:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(value)>max(abs(delta[ix]))*.6 else '#222222')
 cx.text(.855,-.58,'训练稳健尺度',ha='center',va='top',fontsize=7.5)
 label([ax,bx,cx]);save(fig,18)
def run(n):
 if n in [1,4,9,15]:
  import revision_structures
  getattr(revision_structures,f'fig{n:02}')()
 elif n in [12,14]:old(n,{12:9,14:10}[n])
 elif n==16:per(n,'relative_distance_gain')
 elif n==17:per(n,'style_b_gain')
 else:globals()[f'fig{n:02}']()
