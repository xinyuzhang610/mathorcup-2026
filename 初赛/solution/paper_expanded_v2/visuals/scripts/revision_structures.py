from pathlib import Path
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import PowerNorm, LinearSegmentedColormap
import networkx as nx
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import hashlib, json
import prior
R=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parents[1]/'figures'; A=R/'optimization_cross_style_final/analysis'; AR=R/'artifacts'; Q=R/'tables/q2'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],'axes.unicode_minus':False,'font.size':8.5,'svg.fonttype':'none','pdf.fonttype':42})
def save(fig,stem):
 try:
  from export_style import save_figure
  save_figure(fig,O/stem)
 except ImportError:
  O.mkdir(exist_ok=True)
  for ext in ['png','svg','pdf']:fig.savefig(O/f'{stem}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.04)
 plt.close(fig)
def rect(ax,x,y,w,h,t,fs=8.5):
 ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor='black',lw=.85));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.15)
def arrow(ax,a,b,scale=6):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,lw=.85,color='black',shrinkA=0,shrinkB=0))
def frame(ax,x,y,w,h):ax.add_patch(Rectangle((x,y),w,h,fill=False,ec='black',lw=1.15,ls=(0,(4,2))))
def fig04():
 fig,ax=plt.subplots(figsize=(6.4,1.35));ax.set(xlim=(0,12),ylim=(0,2));ax.axis('off');frame(ax,.05,.3,11.9,1.45)
 texts=['外层拆分\n训练 / 测试','训练折处理\n标准化','内层比较\n集成权重','候选模型\n校准区间','外折预测\n与等级映射','汇总 OOF\n误差与覆盖']
 for i,t in enumerate(texts):
  x=.25+i*1.96;rect(ax,x,.72,1.68,.62,t,8)
  if i<5:arrow(ax,(x+1.68,1.03),(x+1.96,1.03))
 save(fig,'figure04')
def fig15():
 fig,ax=plt.subplots(figsize=(6.4,2.8));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off');frame(ax,.06,.12,11.88,4.75)
 for x,t in [(0.35,'A 稀疏 Copula'),(2.65,'B 条件 OT'),(4.95,'C 三方向')]:rect(ax,x,3.85,2.02,.58,t,8)
 # converge before the common count
 for x in [1.36,3.66,5.96]:ax.plot([x,x],[3.85,3.38],color='black',lw=.8)
 ax.plot([1.36,5.96],[3.38,3.38],color='black',lw=.8);arrow(ax,(3.66,3.38),(3.66,3.08))
 rect(ax,2.4,2.48,2.52,.6,'每源 600：1 源点\n+ 599 候选',8);arrow(ax,(4.92,2.78),(5.35,2.78))
 rect(ax,5.35,2.48,2.12,.6,'模型评价与\n移动量计算',8);arrow(ax,(7.47,2.78),(7.83,2.78))
 ax.add_patch(Polygon([[9.0,3.5],[10.18,2.78],[9.0,2.06],[7.83,2.78]],closed=True,fc='#fff9df',ec='black',lw=.85));ax.text(9,2.78,'严格、可信\n距离改善？',ha='center',va='center',fontsize=8)
 rect(ax,9.85,1.04,1.75,.58,'选择端点',8);rect(ax,7.1,.4,1.75,.58,'保留源点',8)
 ax.plot([10.18,10.73,10.73],[2.78,2.78,1.8],color='black',lw=.8);arrow(ax,(10.73,1.8),(10.73,1.62));ax.text(10.48,2.97,'是',fontsize=8)
 ax.plot([9,9,7.98],[2.06,1.4,1.4],color='black',lw=.8);arrow(ax,(7.98,1.4),(7.98,.98));ax.text(8.68,1.7,'否',fontsize=8)
 save(fig,'figure15')
def fig01():
 fig,ax=plt.subplots(figsize=(6.4,4.0));ax.set(xlim=(0,12),ylim=(0,7.2));ax.axis('off');frame(ax,.08,.08,11.84,7.04)
 ax.text(.3,6.83,'数据校核',weight='bold',fontsize=9,bbox={'fc':'white','ec':'none','pad':1})
 rect(ax,1.35,6.35,9.5,.48,'化学谱与品评对齐、缺失及删失、风格与样本、数据拆分',8.3)
 for x,title in [(.35,'问题 1  感官预测'),(6.25,'问题 2  关联与稳定归因')]:
  frame(ax,x,3.48,5.35,2.58);ax.text(x+.15,5.85,title,weight='bold',fontsize=9,bbox={'fc':'white','ec':'none','pad':1})
 for x,items in [(0.55,['训练折预处理','候选模型与收缩凸集成','外折预测、等级与区间','稳健性与敏感性审计']),(6.45,['signed Spearman 网络','TOM 与模块','候选稳定性、逐目标 Top-3','CSS / MCR 与风格混杂审计'])]:
  for y,t in zip([5.25,4.72,4.19,3.66],items):rect(ax,x,y,4.95,.32,t,8.1)
  for y in [5.25,4.72,4.19]:arrow(ax,(x+2.475,y),(x+2.475,y-.21),scale=6)
 arrow(ax,(5.35,6.35),(5.35,6.06));arrow(ax,(9,6.35),(9,6.06))
 frame(ax,.35,.35,11.25,2.35);ax.text(.5,2.48,'问题 3  风格生成与受约束设计',weight='bold',fontsize=9,bbox={'fc':'white','ec':'none','pad':1})
 for x,t in [(.65,'条件 Copula\n生成与分布检验'),(3.35,'A / B / C\n候选生成'),(6.05,'严格约束\n可信域选点'),(8.75,'跨风格、种子\n与风格审计')]:rect(ax,x,1.05,2.35,.8,t,8.1)
 for x in [5.7,8.4]:arrow(ax,(x,1.45),(x+.35,1.45))
 arrow(ax,(5.35,3.48),(5.35,2.7));ax.text(5.45,2.94,'感官代理',fontsize=8)
 arrow(ax,(9,3.48),(9,2.7));ax.text(9.1,2.94,'关联解释',fontsize=8)
 save(fig,'figure01')
def fig09():
 n=pd.read_csv(Q/'q2_network_modules.csv');keys=n.feature.tolist();mat=pd.read_csv(Q/'q2_tom_beta6.csv').set_index('feature').loc[keys,keys].to_numpy();assert mat.shape==(231,231) and np.allclose(mat,mat.T) and np.allclose(np.diag(mat),1)
 major=['M01','M02','M03','M04','M05'];colors=['#2878a0','#c8784a','#4c9176','#a46e99','#ca9d39'];shapes=['o','s','^','D','v'];centers=[(-3,1.0),(-1,1.0),(1,1.0),(3,1.0),(0,-1.1)];pos={};edge=[]
 for mod,center in zip(major,centers):
  ids=np.flatnonzero(n.module.to_numpy()==mod);sub=mat[np.ix_(ids,ids)];pairs=np.transpose(np.triu_indices(len(ids),1));values=sub[pairs[:,0],pairs[:,1]];ix=np.argsort(values)[::-1][:min(len(pairs),len(ids))];g=nx.Graph();g.add_nodes_from(ids);g.add_weighted_edges_from((int(ids[pairs[k,0]]),int(ids[pairs[k,1]]),float(values[k])) for k in ix);local=nx.circular_layout(g,scale=.7)
  for i in ids:pos[int(i)]=np.array(center)+local[i]
  edge.extend([(int(ids[pairs[k,0]]),int(ids[pairs[k,1]]),float(values[k])) for k in ix])
 small=np.flatnonzero(~n.module.isin(major))
 for j,i in enumerate(small):pos[int(i)]=np.array([-3.6+j*.3,-2.25])
 v=R/'optimization_v4/q2/rank_screen';st=pd.read_csv(v/'stability.csv');pf=pd.read_csv(v/'outer_metrics.csv');d=st[st.method=='marginal_spearman'].set_index('target').join(pf[(pf.method=='marginal_spearman')&(pf.adjustment=='plus_style')].set_index('target'),rsuffix='_p')
 fig=plt.figure(figsize=(6.8,7.2));gs=fig.add_gridspec(2,2,height_ratios=[1,1.4],width_ratios=[.78,1.5],left=.11,right=.94,bottom=.16,top=.97,wspace=.4,hspace=.3);ax=fig.add_subplot(gs[0,:]);bx=fig.add_subplot(gs[1,0]);cx=fig.add_subplot(gs[1,1]);ax.axis('off')
 deg=n.degree.to_numpy();maxdeg=deg.max()
 for i,j,w in edge:
  p,q=pos[i],pos[j];dv=q-p;ln=np.linalg.norm(dv)
  if ln>0:
   offset=min(.055,ln*.18);p=p+dv/ln*offset;q=q-dv/ln*offset
   strength=(deg[i]+deg[j])/(2*maxdeg);ax.plot([p[0],q[0]],[p[1],q[1]],color='0.3',lw=.25+.65*strength,alpha=.28+.55*strength,zorder=1)
 for k,mod in enumerate(major):
  ids=np.flatnonzero(n.module.to_numpy()==mod);xy=np.array([pos[int(i)] for i in ids]);ax.scatter(xy[:,0],xy[:,1],s=12+10*deg[ids]/maxdeg,c=colors[k],marker=shapes[k],edgecolor='black',linewidth=.2,label=mod,zorder=2)
 xy=np.array([pos[int(i)] for i in small]);ax.scatter(xy[:,0],xy[:,1],s=16,c='0.5',marker='x',lw=.7,label='M06–M29');ax.set(xlim=(-4.15,4.15),ylim=(-2.6,1.9));ax.legend(loc='lower center',bbox_to_anchor=(.5,-.08),ncol=6,fontsize=8,frameon=False)
 bx.scatter(d.jaccard,d.incremental_skill,s=18,facecolors='none',edgecolors=colors[0]);bx.axhline(0,c='.6',lw=.7);bx.set(xlabel='实体 Top-3 Jaccard',ylabel='相对风格基线预测技能');bx.grid(alpha=.15)
 order=[];bounds=[]
 for mod,g in n.groupby('module',sort=True):
  ids=g.index.to_numpy();sub=mat[np.ix_(ids,ids)]
  if len(ids)>2:
   dist=np.clip(1-sub,0,1);np.fill_diagonal(dist,0);ids=ids[leaves_list(linkage(squareform(dist,checks=False),method='average',optimal_ordering=True))]
  bounds.append((mod,len(order),len(ids)));order.extend(ids.tolist())
 assert len(order)==231 and len(set(order))==231
 im=cx.imshow(mat[np.ix_(order,order)],cmap='YlOrBr',norm=PowerNorm(.5,vmin=0,vmax=1),interpolation='nearest',rasterized=True);
 for k,(mod,start,count) in enumerate(bounds):
  if count>1:cx.add_patch(Rectangle((start-.5,start-.5),count,count,fill=False,lw=.75,ec=colors[k] if k<5 else '.6'))
  if k<5:cx.text(start+count/2,start+count/2,f'{mod}\nn={count}',ha='center',va='center',fontsize=7,color='white',bbox={'fc':colors[k],'ec':'none','pad':.6})
 cx.set_xticks([]);cx.set_yticks([]);cx.set_xlabel('字段：模块内平均连接聚类',fontsize=8)
 dictionary=pd.read_csv(R/'tables/feature_dictionary.csv').set_index('field_name');origins=dictionary.loc[n.iloc[order].feature,'origin'].fillna('unknown').tolist();origin_colors={'Hops':'#168d89','Malt':'#905d3e','Spices':'#d97354','unknown':'#adb7bd','Yeast':'#d9a335','Wild flora':'#7568a5','Others':'#708995','Internal standard solution':'#383c42'}
 from matplotlib.colors import to_rgba
 for y,vals in [(1.035,[colors[major.index(n.iloc[i].module)] if n.iloc[i].module in major else '#adb7bd' for i in order]),(1.005,[origin_colors.get(x,'#adb7bd') for x in origins])]:
  for i,c in enumerate(vals):cx.add_patch(Rectangle((i/231,y),1/231,.022,transform=cx.transAxes,fc=c,ec='none',clip_on=False))
 cx.text(-.03,1.047,'模块',transform=cx.transAxes,ha='right',fontsize=7);cx.text(-.03,1.017,'来源',transform=cx.transAxes,ha='right',fontsize=7)
 cb=fig.colorbar(im,ax=cx,fraction=.05,pad=.03,ticks=[0,.01,.05,.1,.25,.5,1]);cb.ax.tick_params(labelsize=7);cb.set_label('TOM 原值（平方根配色）',fontsize=8)
 for a,l in [(ax,'a'),(bx,'b'),(cx,'c')]:a.text(-.16,1.10 if l=='c' else 1.045,l,transform=a.transAxes,fontsize=9,fontweight='bold',va='bottom')
 handles=[Line2D([],[],marker='s',ls='',color=c,label=o,markersize=5) for o,c in origin_colors.items()];fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,fontsize=7,bbox_to_anchor=(.5,.01))
 save(fig,'figure09')
def figS09():
 d=pd.read_csv(A/'source_risk_OOF_diagnostics.csv');grp=d.groupby(['beer','target_rating']);assert grp.fold.nunique().max()==1 and grp.source_predicted_rating.agg(lambda x:x.max()-x.min()).max()<1e-12;d=d.drop_duplicates(['beer','target_rating']);beers=sorted(d.beer.unique());ratings=['X4vg','diacetyl','dms','stale_hops','t2n'];assert len(beers)==32 and len(d)==160
 err=d.pivot(index='beer',columns='target_rating',values='absolute_error').loc[beers,ratings];up=d.pivot(index='beer',columns='target_rating',values='observed_below_upper').loc[beers,ratings].astype(int);fig,(ax,bx)=plt.subplots(1,2,figsize=(6.3,6.8),layout='constrained');im=ax.pcolormesh(np.arange(6)-.5,np.arange(33)-.5,err.to_numpy(),cmap='YlOrRd',shading='flat',rasterized=False);ax.set_xlim(-.5,4.5);ax.set_ylim(31.5,-.5);ax.set_xticks(range(5),ratings,rotation=45,ha='right');ax.set_yticks(range(32),beers,fontsize=8);ax.set_ylabel('唯一源酒编号');fig.colorbar(im,ax=ax,label='原始均值绝对误差')
 bx.set_xlim(-.5,4.5);bx.set_ylim(31.5,-.5);bx.set_facecolor('#fafafa');bx.set_xticks(range(5),ratings,rotation=45,ha='right');bx.set_yticks([]);bx.set_xticks(np.arange(-.5,5,1),minor=True);bx.set_yticks(np.arange(-.5,32,1),minor=True);bx.grid(which='minor',color='.7',lw=.45);bx.tick_params(which='minor',bottom=False,left=False)
 for i in range(32):
  for j in range(5):bx.plot(j,i,marker='o',ms=3.6,mec='#2878a0',mfc='#2878a0' if up.iloc[i,j] else 'white',mew=.8)
 bx.set_title('源实测不超过预测上界',fontsize=8.5);bx.legend(handles=[Line2D([],[],marker='o',ls='',color='#2878a0',label='是',markersize=5),Line2D([],[],marker='o',ls='',mec='#2878a0',mfc='white',label='否',markersize=5)],frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.035),fontsize=8)
 for a,l in [(ax,'a'),(bx,'b')]:a.text(-.12,1.045,l,transform=a.transAxes,fontsize=9,fontweight='bold',va='bottom')
 save(fig,'supplement09')
if __name__=='__main__':
 for x in sys.argv[1:]:globals()['fig'+x]()
