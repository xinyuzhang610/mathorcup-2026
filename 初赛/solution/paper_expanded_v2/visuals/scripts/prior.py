from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

import networkx as nx
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]/'figures'
A=ROOT/'optimization_cross_style_final'/'analysis'; AR=ROOT/'artifacts'; Q=ROOT/'tables'/'q2'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],'axes.unicode_minus':False,'font.size':8.5,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
C=['#0072B2','#D55E00','#009E73']; M=['o','s','^']
methods=['A_sparse_copula','B_conditional_ot','C_original']
def save(fig,n):
 for ext in ['png','svg','pdf']: fig.savefig(OUT/f'figure{n:02d}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.04)
 plt.close(fig)
def panel(ax,label): ax.text(-.12,1.045,label,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom',ha='left')
def read(n):return pd.read_csv(A/n)
def method_map(x): return 'A' if str(x).startswith('A_') else ('B' if str(x).startswith('B_') else 'C')
def figure01():
 fig,ax=plt.subplots(figsize=(6.3,2.6));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
 boxes=[(0.1,1.8,1.6,1.2,'原始数据\n质量审计'),(2.3,3.35,2.2,1.1,'Q1\n联合感官预测'),(2.3,1.8,2.2,1.1,'Q2\n关联与稳定归因'),(2.3,.25,2.2,1.1,'Q3\n风格分布生成'),(5.4,1.8,2.3,1.2,'受约束化学谱设计\nA / B / C'),(8.7,1.8,2.8,1.2,'折外与独立重放\n风格及敏感性审计')]
 for x,y,w,h,t in boxes: ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.13',fc='#f2f7fa',ec='#315e75',lw=1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.5)
 for p,q in [((1.7,2.4),(2.3,3.9)),((1.7,2.4),(2.3,2.35)),((1.7,2.4),(2.3,.8)),((4.5,3.9),(5.4,2.65)),((4.5,.8),(5.4,2.05)),((7.7,2.4),(8.7,2.4))]:ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=10,lw=1,color='#526b77'))
 save(fig,1)
def figure02():
 z=np.load(AR/'q1_outer_predictions.npz');b=np.load(AR/'data_bundle.npz'); y=z['truth'][:,:50];p=z['Adaptive_ensemble'][:,:50];r=1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0);mae=np.abs(y-p).mean(0);names=b['target_names']; order=np.argsort(r)[::-1]
 fig,axs=plt.subplots(2,2,figsize=(6.3,7.35),gridspec_kw={'width_ratios':[1.4,1]})
 for part in range(2):
  ix=order[part*25:(part+1)*25];ax,bx=axs[part];ypos=np.arange(25)
  ax.scatter(r[ix],ypos,s=11,c=C[0]);ax.axvline(0,c='0.6',lw=.7);ax.set_yticks(ypos,[str(v).replace('_',' ') for v in names[ix]],fontsize=8.2);ax.set_ylim(25,-1);ax.set_xlabel('折外 $R^2$');ax.set_xlim(min(-.15,float(r.min())-.02),max(.8,float(r.max())+.02));ax.grid(axis='x',alpha=.15)
  bx.scatter(mae[ix],ypos,s=11,marker='s',c=C[1]);bx.set_yticks([]);bx.set_ylim(ax.get_ylim());bx.set_xlabel('MAE');bx.set_xlim(0,max(.5,float(mae.max())+.02));bx.grid(axis='x',alpha=.15)
  ax.text(.015,.98,'ac'[part],transform=ax.transAxes,fontsize=9,fontweight='bold',va='top');bx.text(.015,.98,'bd'[part],transform=bx.transAxes,fontsize=9,fontweight='bold',va='top')
 fig.subplots_adjust(left=.25,right=.98,bottom=.05,top=.99,wspace=.12,hspace=.14);save(fig,2)
def figure03():
 n=pd.read_csv(Q/'q2_network_modules.csv');tom=pd.read_csv(Q/'q2_tom_beta6.csv').set_index('feature');keys=n.feature.tolist();mat=tom.loc[keys,keys].to_numpy(); major=['M01','M02','M03','M04','M05'];centers=[(-2.6,1.1),(0,1.1),(2.6,1.1),(-1.35,-1.4),(1.35,-1.4)];colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'];shapes=['o','s','^','D','v'];pos={}; edges=[]
 for mod,center in zip(major,centers):
  ids=np.flatnonzero(n.module.to_numpy()==mod);sub=mat[np.ix_(ids,ids)];pairs=np.transpose(np.triu_indices(len(ids),1));values=sub[pairs[:,0],pairs[:,1]];order=np.argsort(values)[::-1][:min(len(pairs),2*len(ids))]; graph=nx.Graph();graph.add_nodes_from(ids);graph.add_weighted_edges_from((int(ids[pairs[k,0]]),int(ids[pairs[k,1]]),float(values[k])) for k in order);connected=[node for node,degree in graph.degree() if degree>0];isolated=[node for node,degree in graph.degree() if degree==0];local=nx.circular_layout(graph.subgraph(connected),scale=.66)
  for j,node in enumerate(isolated):
   theta=2*np.pi*j/max(1,len(isolated));local[node]=np.array([.94*np.cos(theta),.94*np.sin(theta)])
  for i in ids:pos[int(i)]=np.array(center)+local[int(i)]
  edges.extend([(int(ids[pairs[k,0]]),int(ids[pairs[k,1]])) for k in order])
 # Small modules remain distinct nodes; layout does not imply they form one module.
 small=np.flatnonzero(~n.module.isin(major));
 for j,i in enumerate(small):pos[int(i)]=np.array([-3.4+(j%12)*.62,-2.75-(j//12)*.34])
 lookup=n.copy();lookup['layout_x']=[pos[i][0] for i in range(len(n))];lookup['layout_y']=[pos[i][1] for i in range(len(n))];destination=Path(__file__).resolve().parents[1]/'data';destination.mkdir(exist_ok=True);lookup.to_csv(destination/'figure03_node_lookup.csv',index=False,encoding='utf-8-sig')
 v=ROOT/'optimization_v4/q2/rank_screen';stab=pd.read_csv(v/'stability.csv');perf=pd.read_csv(v/'outer_metrics.csv');st=stab[stab.method=='marginal_spearman'].set_index('target');pf=perf[(perf.method=='marginal_spearman')&(perf.adjustment=='plus_style')].set_index('target');d=st.join(pf,rsuffix='_p');top3=pd.read_csv(v/'full_top3.csv');top3=top3[(top3.method=='marginal_spearman')&(top3.target=='A_malt_all')].sort_values('rank')
 fig=plt.figure(figsize=(6.3,5.4));grid=fig.add_gridspec(2,2,height_ratios=[1.8,1]);ax=fig.add_subplot(grid[0,:]);bx=fig.add_subplot(grid[1,0]);cx=fig.add_subplot(grid[1,1]);
 from matplotlib.patches import Circle
 graph=nx.Graph();graph.add_edges_from(edges);nx.draw_networkx_edges(graph,pos,ax=ax,width=.45,edge_color='0.45',alpha=.65)
 for j,(mod,center) in enumerate(zip(major,centers)):
  ax.add_patch(Circle(center,1.02,fill=True,facecolor=colors[j],edgecolor=colors[j],alpha=.05,lw=.8));ids=np.flatnonzero(n.module.to_numpy()==mod);sizes=12+2.6*n.iloc[ids].degree.to_numpy();nx.draw_networkx_nodes(graph,pos,nodelist=ids,ax=ax,node_size=sizes,node_color=colors[j],node_shape=shapes[j],edgecolors='black',linewidths=.15,label=mod)
 nx.draw_networkx_nodes(graph,pos,nodelist=list(map(int,small)),ax=ax,node_size=15,node_color='#555555',node_shape='x',linewidths=.6,label='M06–M29')
 for j,mod in enumerate(['M01','M02','M03']):
  rows=n[n.module==mod];i=int(rows.degree.idxmax());xy=pos[i];ax.annotate(n.loc[i,'feature'].replace('.',' '),xy=xy,xytext=(centers[j][0],2.38),ha='center',fontsize=8,arrowprops={'arrowstyle':'-','lw':.5,'color':'0.35'})
 ax.set(xlim=(-4,4),ylim=(-3.35,2.75));ax.axis('off');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.08),ncol=6,fontsize=8,frameon=False,markerscale=1.2)
 bx.scatter(d.jaccard,d.incremental_skill,s=18,facecolors='none',edgecolors=C[0]);bx.axhline(0,c='0.6',lw=.7);bx.set(xlabel='实体 Top-3 Jaccard',ylabel='相对风格基线预测技能');bx.grid(alpha=.15)
 order=np.argsort(n.module.to_numpy());cx.imshow(mat[np.ix_(order,order)],cmap='Blues',vmin=0,vmax=1,aspect='auto');cx.set(xlabel='字段（按模块排序）',ylabel='字段',title='TOM 拓扑重叠');panel(ax,'a');panel(bx,'b');panel(cx,'c');fig.subplots_adjust(left=.14,right=.98,bottom=.08,top=.97,wspace=.95,hspace=.38);save(fig,3)
def figure04():
 d=pd.read_csv(AR/'q3_validation.csv');styles=['Kriek','Lambic','Pils/Lager','Tripel'];fig=plt.figure(figsize=(6.3,5.5));grid=fig.add_gridspec(2,2,height_ratios=[1,1.05]);axs=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])];cx=fig.add_subplot(grid[1,:])
 for ax,col,lab in zip(axs,['w1_scaled','corr_rmse'],['标准化边际 W1','相关结构 RMSE']):
  for i,style in enumerate(styles):
   x=d[d['style']==style][col].dropna();ax.scatter(x,np.full(len(x),i)+np.linspace(-.12,.12,len(x)),s=15,facecolors='none',edgecolors=C[0])
  ax.set_yticks(range(len(styles)),styles);ax.set(xlabel=lab,ylim=(-1,len(styles)),xlim=(0,None));ax.grid(axis='x',alpha=.16)
 data=np.load(AR/'data_bundle.npz');generated=pd.read_csv(AR/'q3_generated.csv');ix=list(data['feature_names']).index('DMS');groups=[];positions=[]
 for i,style in enumerate(['Kriek','Lambic','Tripel']):
  obs=data['X_raw'][data['styles']==style,ix];obs=obs[np.isfinite(obs)];sim=generated.loc[generated['style']==style,'DMS'].dropna().to_numpy();groups.extend([obs,sim]);positions.extend([i*3-.5,i*3+.5])
 box=cx.boxplot(groups,positions=positions,widths=.7,patch_artist=True,showfliers=True,medianprops={'color':'black'},flierprops={'marker':'.','markersize':3},whiskerprops={'lw':.7},capprops={'lw':.7})
 for i,patch in enumerate(box['boxes']):patch.set(facecolor='#bfd8e5' if i%2==0 else '#edc0a3',hatch='' if i%2==0 else '//',edgecolor='0.35',linewidth=.7)
 cx.set_xticks([i*3 for i in range(3)],['Kriek','Lambic','Tripel']);cx.set_ylabel('DMS 模型输入值');cx.legend(handles=[Line2D([],[],color='#548ca6',lw=5,label='观测'),Line2D([],[],color='#d48652',lw=5,label='生成')],frameon=False,loc='upper left',ncol=2,fontsize=8);panel(axs[0],'a');panel(axs[1],'b');panel(cx,'c');fig.tight_layout();save(fig,4)
def figure05():
 d=read('method_comparison.csv');pairs=list(dict.fromkeys(d.source+' → '+d.target));seeds=sorted(d.seed.unique());fig,axs=plt.subplots(1,3,figsize=(6.3,4),sharey=True)
 for k,pair in enumerate(pairs):
  sub=d[(d.source+' → '+d.target)==pair]
  for j,method in enumerate(['A','B','C']):
   for h,seed in enumerate(seeds):
    x=sub[(sub.method.map(method_map)==method)&(sub.seed==seed)].iloc[0]; yy=k*3+j+(h-.5)*.22
    for ax,val in zip(axs,[x.target_improvement_rate,x.mean_relative_gain_all_sources,x.B_supported_rate]):ax.scatter(val,yy,color=C[j],marker=M[h],s=24,clip_on=False)
 for ax,l in zip(axs,['严格目标改善比例','平均相对距离改善','风格审计同向比例']):ax.set_xlabel(l);ax.axvline(0,c='0.7',lw=.6);ax.grid(axis='x',alpha=.15)
 axs[0].set_yticks([i*3+j for i in range(len(pairs)) for j in range(3)],[f'{pairs[i]}  {m}' for i in range(len(pairs)) for m in ['A','B','C']],fontsize=8);axs[0].invert_yaxis();axs[0].set_xlim(0,1);axs[2].set_xlim(0,1);axs[1].set_xlim(left=0);axs[2].legend(handles=[Line2D([],[],marker='o',ls='',c='black',label=str(seeds[0])),Line2D([],[],marker='s',ls='',c='black',label=str(seeds[1]))],loc='upper right',fontsize=8);fig.tight_layout();save(fig,5)
def figure06():
 d=read('per_source_results.csv');d=d[(d.source=='Pils/Lager')&(d.target=='Tripel')];fig,axs=plt.subplots(1,2,figsize=(6.3,3.3));
 for k,(seed,ax) in enumerate(zip(sorted(d.seed.unique()),axs)):
  for j,m in enumerate(['A','B','C']):
   z=d[(d.seed==seed)&(d.method.map(method_map)==m)];ax.scatter(z.movement,z.relative_distance_gain,marker=M[j],s=24,edgecolors=C[j],facecolors='none',label=m,clip_on=False)
  ax.set(xlabel='化学谱移动量',ylabel='相对距离改善',title=str(seed),xlim=(0,None),ylim=(0,None));ax.grid(alpha=.15)
 axs[1].legend(title='方法',frameon=False);fig.tight_layout();save(fig,6)
def figure07():
 d=read('active_constraints.csv');d=d[(d.source=='Pils/Lager')&(d.target=='Tripel')&(d.seed==20261028)];g=d.groupby('risk')[['n_violating','n_forward_moving_trusted']].sum();g=g[g.n_forward_moving_trusted>0];g['fraction']=g.n_violating/g.n_forward_moving_trusted;g=g.sort_values('fraction').tail(6)
 base=ROOT/'optimization_cross_style_final/results/Pils_Lager_to_Tripel/seed_20261028';sp=base/'fold_1/beer_209/A_sparse_copula';fp=base/'fold_0/beer_139/A_sparse_copula';meta=json.loads((sp/'metadata.json').read_text(encoding='utf-8'));z=np.load(sp/'arrays.npz');data=np.load(AR/'data_bundle.npz');train=data['X_raw'][meta['train_indices']];med=np.nanmedian(train,axis=0);med=np.where(np.isfinite(med),med,0);train=np.where(np.isfinite(train),train,med);scale=np.maximum(np.quantile(train,.75,axis=0)-np.quantile(train,.25,axis=0),.1*np.std(train,axis=0));scale=np.where(np.isfinite(scale)&(scale>1e-8),scale,1);delta=(z['spectra'][meta['best_candidate_id']]-z['source_filled'])/scale;ci=pd.read_csv(sp/'candidates.csv');assert np.isclose(np.max(np.abs(delta)),ci.loc[ci.candidate_id==meta['best_candidate_id'],'max_scaled_change'].iloc[0]);ix=np.argsort(np.abs(delta))[-5:];fail=pd.read_csv(fp/'candidates.csv');fail=fail[fail.candidate_id>0];vals=[int(fail.movement_pass.sum()),int((fail.movement_pass&fail.strict_proxy).sum()),int((fail.movement_pass&fail.strict_proxy&fail.trust_pass).sum()),int(fail.strict_trust_distance.sum())]
 fig=plt.figure(figsize=(6.3,5.8));grid=fig.add_gridspec(2,2,height_ratios=[1,1.05]);ax=fig.add_subplot(grid[0,0]);bx=fig.add_subplot(grid[0,1]);cx=fig.add_subplot(grid[1,:]);ax.barh(range(len(g)),g.fraction,color='#76a7bc');ax.set_yticks(range(len(g)),g.index.str.replace('upper_delta_','上界 ',regex=False).str.replace('raw_delta_','均值 ',regex=False),fontsize=8);ax.set(xlim=(0,1),xlabel='候选违反比例')
 bx.barh(range(4),vals,color=['#95b6c5','#5b92aa','#c98e60','#676767']);bx.set_yticks(range(4),['移动达标','严格代理可行','严格且可信','严格且目标改善']);bx.invert_yaxis();bx.set(xlim=(0,660),xlabel='候选数（共 599）',title='源酒 139');
 for i,v in enumerate(vals):bx.text(v+8,i,str(v),va='center',fontsize=8);
 cx.barh(range(5),delta[ix],color=C[0]);cx.set_yticks(range(5),z['feature_names'][ix],fontsize=8);cx.axvline(0,color='0.4',lw=.7);cx.set(xlabel='端点 − 源谱（训练稳健尺度）',title='源酒 209 的主要变化');panel(ax,'a');panel(bx,'b');panel(cx,'c');fig.tight_layout();save(fig,7)
def figure08():
 d=read('method_comparison.csv');d=d[(d.source=='Pils/Lager')&(d.target=='Tripel')];fig,axs=plt.subplots(1,2,figsize=(6.3,2.8),sharey=True);cols=['fixed_endpoint_maxscale_le_1','fixed_endpoint_maxscale_le_3','fixed_endpoint_maxscale_le_5','fixed_endpoint_maxscale_le_10'];
 for ax,seed in zip(axs,sorted(d.seed.unique())):
  for j,m in enumerate(['A','B','C']):
   r=d[(d.seed==seed)&(d.method.map(method_map)==m)].iloc[0];ax.plot([1,3,5,10],r[cols].to_numpy(dtype=float)/r.n_sources,marker=M[j],color=C[j],label=m,clip_on=False)
  ax.set(xlabel='最大单字段变化阈值',ylabel='保留比例',ylim=(0,1),title=str(seed));ax.set_xticks([1,3,5,10]);ax.grid(alpha=.15)
 axs[1].legend(title='方法',frameon=False);fig.tight_layout();save(fig,8)



def figure09():
 p=ROOT/'challengers_20261028/q2_cluster';css=pd.read_csv(p/'complete_algorithm_stability.csv');css=css[css.method=='sparse'].set_index('target');mcr=pd.read_csv(p/'rashomon/attribution_agreement.csv');mcr=mcr[mcr.epsilon==.1];names=list(css.index);fig,(ax,bx)=plt.subplots(1,2,figsize=(6.3,3.8),sharey=True);y=np.arange(len(names));ax.scatter(css.loc[names,'jaccard'],y,c=C[0],s=26);ax.set_yticks(y,names);ax.invert_yaxis();ax.set(xlim=(0,1),xlabel='CSS 重采样 Jaccard',title='稀疏 Top-3');ax.grid(axis='x',alpha=.15)
 for k,(fold,mark) in enumerate(zip([0,1,2],['o','s','^'])):
  t=mcr[mcr.fold==fold].set_index('target').loc[names];bx.scatter(t.mean_top3_pairwise_jaccard,y+(k-1)*.12,marker=mark,s=24,facecolors='none',edgecolors=C[k],label=f'折 {fold+1}')
 bx.set(xlim=(0,1),xlabel='MCR 模型对间 Jaccard');bx.grid(axis='x',alpha=.15);bx.legend(frameon=False,fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.03));panel(ax,'a');panel(bx,'b');fig.tight_layout();save(fig,9)


def figure10():
 from matplotlib.patches import Ellipse
 from matplotlib.colors import TwoSlopeNorm
 from matplotlib.cm import ScalarMappable
 z=np.load(AR/'data_bundle.npz');g=pd.read_csv(AR/'q3_generated.csv');names=list(z['feature_names']);raw=z['X_raw'].astype(float);gen=g[names].to_numpy(float);med=np.nanmedian(raw,axis=0);med=np.where(np.isfinite(med),med,0);x=np.where(np.isfinite(raw),raw,med);y=np.where(np.isfinite(gen),gen,med);mu=x.mean(axis=0);sd=x.std(axis=0);sd=np.where(sd>1e-8,sd,1);xs=(x-mu)/sd;ys=(y-mu)/sd;_,sv,vt=np.linalg.svd(xs,full_matrices=False);xp=xs@vt[:2].T;yp=ys@vt[:2].T;frac=sv**2/(sv**2).sum();styles=['Kriek','Lambic','Tripel'];markers=['o','s','^'];fig=plt.figure(figsize=(6.3,5.8));grid=fig.add_gridspec(2,3,left=.10,right=.97,bottom=.20,top=.96,height_ratios=[1.25,1],wspace=.35,hspace=.35);ax=fig.add_subplot(grid[0,:]);rings=[fig.add_subplot(grid[1,i],projection='polar') for i in range(3)]
 for k,style in enumerate(styles):
  o=xp[z['styles']==style];p=yp[g['style'].to_numpy()==style];ax.scatter(p[:,0],p[:,1],marker=markers[k],s=14,facecolors='none',edgecolors=C[k],linewidths=.5,alpha=.35);ax.scatter(o[:,0],o[:,1],marker=markers[k],s=25,c=C[k],edgecolors='black',linewidths=.3,label=f'{style} (n={len(o)})');cov=np.cov(o.T);eig,vec=np.linalg.eigh(cov);eig=np.maximum(eig,0);ang=np.degrees(np.arctan2(vec[1,1],vec[0,1]));ax.add_patch(Ellipse(o.mean(0),2*np.sqrt(eig[1]),2*np.sqrt(eig[0]),angle=ang,fill=False,ls='--',lw=.8,color=C[k]))
 ax.set(xlabel=f'PC1 ({frac[0]*100:.1f}%)',ylabel=f'PC2 ({frac[1]*100:.1f}%)');ax.grid(alpha=.12);stylelegend=ax.legend(loc='upper right',fontsize=8,frameon=False);ax.add_artist(stylelegend);ax.legend(handles=[Line2D([],[],ls='',marker='o',markerfacecolor='0.35',markeredgecolor='0.35',label='观测'),Line2D([],[],ls='',marker='o',markerfacecolor='none',markeredgecolor='0.35',label='生成')],loc='lower right',fontsize=8,frameon=False)
 features=['DMS','ethyl_acetate','ethyl_hexanoate','isoamyl_alcohol','phenethyl_alcohol','X4VG','X2.3.butanedione','X.E..2.nonenal'];ix=[names.index(f) for f in features];data=[]
 for style in styles:data.append([xs[z['styles']==style][:,ix].mean(0),ys[g['style'].to_numpy()==style][:,ix].mean(0)])
 data=np.asarray(data);lim=np.ceil(max(1,float(np.max(np.abs(data))))*10)/10;norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim);cmap=plt.get_cmap('RdBu_r');theta=np.arange(8)*2*np.pi/8
 for k,rx in enumerate(rings):
  rx.set_theta_offset(np.pi/2);rx.set_theta_direction(-1);rx.grid(False)
  for j in range(2):rx.bar(theta,np.ones(8),width=2*np.pi/8,bottom=1+j,color=cmap(norm(data[k,j])),edgecolor='white',linewidth=.8,align='center')
  rx.set_ylim(0,3);rx.set_yticks([]);rx.set_xticks(theta,[str(i) for i in range(1,9)],fontsize=8);rx.tick_params(axis='x',pad=2);rx.spines['polar'].set_visible(False);rx.text(0,0,styles[k],ha='center',va='center',fontsize=8)
 panel(ax,'a');panel(rings[0],'b');cax=fig.add_axes([.27,.145,.46,.018]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal');cb.set_ticks([-lim,0,lim],labels=[f'{-lim:.1f}','0',f'{lim:.1f}']);cb.ax.tick_params(labelsize=8,pad=1);fig.text(.5,.085,'内圈观测  外圈生成   相对全体观测均值（SD）',ha='center',fontsize=8)
 fig.text(.5,.046,'1 DMS    2 乙酸乙酯    3 己酸乙酯    4 异戊醇',ha='center',fontsize=8);fig.text(.5,.008,'5 苯乙醇    6 4VG    7 二乙酰    8 反-2-壬烯醛',ha='center',fontsize=8)
 save(fig,10)




