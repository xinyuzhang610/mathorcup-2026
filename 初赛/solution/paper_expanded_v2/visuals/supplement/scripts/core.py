from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from scipy.stats import gaussian_kde
import networkx as nx
R=Path(__file__).resolve().parents[4];O=Path(__file__).resolve().parents[1]/'figures';AR=R/'artifacts';T=R/'tables';A=R/'optimization_cross_style_final/analysis'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
C=['#2878a0','#c8784a','#4c9176']
def save(fig,n):
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
 from export_style import save_figure
 O.mkdir(parents=True,exist_ok=True)
 save_figure(fig,O/f'supplement{n:02}')
 plt.close(fig)

def labels(axs):
 for i,ax in enumerate(np.array(axs,dtype=object).flat):ax.text(-.12,1.04,chr(97+i),transform=ax.transAxes,ha='left',va='bottom',weight='bold',fontsize=9)
def data():return np.load(AR/'data_bundle.npz')
def preds():return np.load(AR/'q1_outer_predictions.npz')
def grade(p):
 p=np.clip(p,0,6).copy()
 for j in [0,5,10,15,20,25]:p[:,j+1:j+5]=np.minimum(p[:,j+1:j+5],p[:,j,None])
 return np.floor(p+.5).astype(int)
def fig01():
 z=preds();d=data();t=z['truth'][:,:50];p=z['Adaptive_ensemble'][:,:50];r=1-((t-p)**2).sum(0)/((t-t.mean(0))**2).sum(0);ix=np.argsort(r)[::-1];fig,axs=plt.subplots(1,2,figsize=(6.3,8.1),sharex=True,layout='constrained')
 for k,ax in enumerate(axs):
  j=ix[k*25:(k+1)*25];ax.scatter(r[j],range(25),c=C[0],s=17);ax.axvline(0,c='.5',lw=.7);ax.set_yticks(range(25),d['target_names'][j],fontsize=8);ax.invert_yaxis();ax.set_xlabel('外折 R²');ax.grid(axis='x',alpha=.15)
 labels(axs);save(fig,1)
def fig02():
 z=preds();d=data();p=z['Adaptive_ensemble'][:,50:];t=z['truth'][:,50:];acc=(grade(p)==np.floor(t+.5).astype(int)).mean(0);raw=np.clip(p,0,6).copy();
 for j in [0,5,10,15,20,25]:raw[:,j+1:j+5]=np.minimum(raw[:,j+1:j+5],raw[:,j,None])
 mae=np.abs(raw-t).mean(0);order=np.argsort(acc)[::-1];fig,axs=plt.subplots(2,2,figsize=(6.3,8.3),layout='constrained')
 for k in range(2):
  j=order[k*25:(k+1)*25];ax,bx=axs[k];ax.scatter(acc[j],range(25),s=14,c=C[0]);ax.set_yticks(range(25),d['target_names'][j],fontsize=8);ax.set_xlim(0,1);ax.invert_yaxis();ax.set_xlabel('等级准确率');bx.scatter(mae[j],range(25),s=14,c=C[1]);bx.set_yticks([]);bx.invert_yaxis();bx.set(xlim=(0,None),xlabel='原始均值 MAE')
 labels(axs);save(fig,2)
def fig03():
 z=preds();d=data();res=z['Adaptive_ensemble'][:,:50]-z['truth'][:,:50];ix=np.argsort(d['styles'],kind='stable');lim=float(np.max(np.abs(res)));fig,ax=plt.subplots(figsize=(6.3,4.8),layout='constrained');im=ax.imshow(res[ix],aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest');ax.set_xticks([0,9,19,29,39,49],[1,10,20,30,40,50]);ax.set(xlabel='属性序号（1–50）',ylabel='啤酒（按风格排序）');fig.colorbar(im,ax=ax,label='预测 − 实测（z）');save(fig,3)
def fig04():
 d=data();styles=pd.Series(d['styles']).value_counts().head(6);v=d['y_raw'][:,list(d['target_names']).index('overall')];grid=np.linspace(0,6,300);fig,ax=plt.subplots(figsize=(6.3,4.2),layout='constrained')
 for j,(style,n) in enumerate(styles.items()):
  x=v[d['styles']==style];k=gaussian_kde(x);y=k(grid);y=y/(max(y)*1.15);ax.fill_between(grid,j,j+y,color=C[j%3],alpha=.5);ax.plot(grid,j+y,color=C[j%3],lw=.8)
 ax.set_yticks(range(len(styles)),[f'{s} (n={n})' for s,n in styles.items()]);ax.set(xlabel='总体喜好原始评分均值',ylabel='风格',xlim=(0,6));save(fig,4)
def fig05():
 n=pd.read_csv(T/'q2/q2_network_modules.csv');keys=n.feature.tolist();tom=pd.read_csv(T/'q2/q2_tom_beta6.csv').set_index('feature').loc[keys,keys].to_numpy();mods=sorted(n.module.unique());fig,ax=plt.subplots(figsize=(6.3,6.5),layout='constrained');ax.set(xlim=(-4.7,4.7),ylim=(-4.5,4.3));ax.axis('off');colors=['#2878a0','#c8784a','#4c9176','#a46e99','#ca9d39'];centers=[(-3,2.3),(0,2.3),(3,2.3),(-1.5,-.25),(1.5,-.25)]
 for k,mod in enumerate(mods):
  ids=np.flatnonzero(n.module.to_numpy()==mod);N=len(ids)
  if k<5:
   cx,cy=centers[k];r=.84;pos={int(i):(cx+r*np.cos(2*np.pi*j/N),cy+r*np.sin(2*np.pi*j/N)) for j,i in enumerate(ids)};pairs=np.transpose(np.triu_indices(N,1));v=tom[np.ix_(ids,ids)][pairs[:,0],pairs[:,1]];chosen=np.argsort(v)[::-1][:min(len(v),2*N)]
   for q in chosen:
    a,b=ids[pairs[q]];ax.plot([pos[int(a)][0],pos[int(b)][0]],[pos[int(a)][1],pos[int(b)][1]],c='0.5',alpha=.3,lw=.35)
   ax.scatter([pos[int(i)][0] for i in ids],[pos[int(i)][1] for i in ids],s=10+2*n.iloc[ids].degree,c=colors[k],edgecolors='white',linewidths=.2);ax.text(cx,cy+1.03,f'{mod} (n={N})',ha='center',fontsize=8);hub=n.iloc[ids].sort_values('degree',ascending=False).iloc[0].feature;ax.text(cx,cy-1.03,hub.replace('.',' '),ha='center',va='top',fontsize=8)
  else:
   j=k-5;cx=-4.1+(j%8)*1.17;cy=-2.15-(j//8)*.8;ax.text(cx,cy+.25,mod,ha='center',fontsize=8)
   if N==2:ax.plot([cx-.1,cx+.1],[cy,cy],c='0.5',lw=.7);ax.scatter([cx-.1,cx+.1],[cy,cy],s=15,c='0.4')
   else:ax.scatter([cx],[cy],s=15,c='0.4')
 save(fig,5)
def fig06():
 d=data();n=pd.read_csv(T/'q2/q2_network_modules.csv');names=list(d['feature_names']);X=d['X_raw'].astype(float);mu=np.nanmean(X,axis=0);sd=np.nanstd(X,axis=0);sd=np.where(sd>1e-10,sd,1);Z=(np.where(np.isfinite(X),X,mu)-mu)/sd;mods=sorted(n.module.unique());M=np.column_stack([Z[:,[names.index(x) for x in n.loc[n.module==m,'feature']]].mean(1) for m in mods]);Y=d['y_z'];corr=np.corrcoef(M.T,Y.T)[:len(mods),len(mods):];fig,ax=plt.subplots(figsize=(6.3,6.6),layout='constrained');im=ax.imshow(corr,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r');ax.set_yticks(range(len(mods)),mods);ax.set_xticks([0,9,19,29,39,49],[1,10,20,30,40,50]);ax.set(xlabel='感官属性序号',ylabel='网络模块');fig.colorbar(im,ax=ax,label='Pearson r');save(fig,6)
def fig07():
 d=data();X=d['X_raw'].astype(float);mu=np.nanmean(X,axis=0);sd=np.nanstd(X,axis=0);sd=np.where(sd>1e-10,sd,1);Z=(np.where(np.isfinite(X),X,mu)-mu)/sd;styles=pd.Series(d['styles']).value_counts();V=np.stack([Z[d['styles']==s].mean(0) for s in styles.index]);corr=np.corrcoef(V);fig,ax=plt.subplots(figsize=(6.3,6.1),layout='constrained');im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_yticks(range(len(styles)),[f'{s} (n={n})' for s,n in styles.items()],fontsize=8);ax.set_xticks([0,4,9,14,19,21],[1,5,10,15,20,22]);ax.set_xlabel('风格序号（同纵轴）');fig.colorbar(im,ax=ax,label='风格均值谱 Pearson r');save(fig,7)
def fig08():
 d=data();g=pd.read_csv(AR/'q3_sensory_profile.csv');names=list(d['target_names']);raw=d['y_raw'];mu=raw.mean(0);sd=np.maximum(raw.std(0),1e-8);styles=['Kriek','Lambic','Tripel'];V=np.array([[((raw[d['styles']==s]-mu)/sd).mean(0),((g.loc[g['style']==s,['pred_raw_'+x for x in names]].to_numpy()-mu)/sd).mean(0)] for s in styles]);lim=np.ceil(max(1,np.abs(V).max())*10)/10;norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim);cmap=plt.get_cmap('RdBu_r');fig,axs=plt.subplots(1,3,figsize=(6.3,3.3),subplot_kw={'projection':'polar'},layout='constrained');theta=np.arange(50)*2*np.pi/50
 for k,ax in enumerate(axs):
  ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1);ax.grid(False)
  for j in range(2):ax.bar(theta,np.ones(50),width=2*np.pi/50,bottom=1+j,color=cmap(norm(V[k,j])),edgecolor='white',linewidth=.25)
  ax.set_ylim(0,3);ax.set_yticks([]);ix=[0,9,19,29,39];ax.set_xticks(theta[ix],[1,10,20,30,40],fontsize=8);ax.spines['polar'].set_visible(False);ax.text(0,0,styles[k],ha='center',va='center',fontsize=8)
 labels(axs);fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axs,orientation='horizontal',fraction=.06,pad=.15,label='相对全体观测均值（SD）');save(fig,8)
def fig09():
 d=pd.read_csv(A/'source_risk_OOF_diagnostics.csv');grp=d.groupby(['beer','target_rating']);assert grp.fold.nunique().max()==1 and grp.source_predicted_rating.agg(lambda x:x.max()-x.min()).max()<1e-12;d=d.drop_duplicates(['beer','target_rating']);beers=sorted(d.beer.unique());ratings=['X4vg','diacetyl','dms','stale_hops','t2n'];assert len(beers)==32 and len(d)==160
 err=d.pivot(index='beer',columns='target_rating',values='absolute_error').loc[beers,ratings];up=d.pivot(index='beer',columns='target_rating',values='observed_below_upper').loc[beers,ratings].astype(int);fig,(ax,bx)=plt.subplots(1,2,figsize=(6.3,6),layout='constrained');im=ax.imshow(err,cmap='YlOrRd',aspect='auto');ax.set_xticks(range(5),ratings,rotation=45,ha='right');ax.set_yticks(range(32),beers,fontsize=8);ax.set_ylabel('唯一源酒编号');fig.colorbar(im,ax=ax,label='原始均值绝对误差');bx.imshow(up,cmap='Blues',vmin=0,vmax=1,aspect='auto');bx.set_xticks(range(5),ratings,rotation=45,ha='right');bx.set_yticks([]);bx.set_title('源实测不超过预测上界（1=是）');labels([ax,bx]);save(fig,9)
def fig10():
 d=pd.read_csv(A/'per_source_results.csv');assert len(d)==258;fig,axs=plt.subplots(1,2,figsize=(6.3,3.4),layout='constrained');methods=['A_sparse_copula','B_conditional_ot','C_legacy_sparse']
 for k,m in enumerate(methods):
  for h,seed in enumerate(sorted(d.seed.unique())):
   q=d[(d.method==m)&(d.seed==seed)];
   for ax,col in zip(axs,['max_scaled_change','n_changed_compounds']):ax.scatter(q[col],q.relative_distance_gain,s=18,c=C[k],marker=['o','s'][h],alpha=.55)
 axs[0].set(xlabel='最大字段变化（训练稳健尺度）',ylabel='相对距离改善');axs[1].set(xlabel='变化的化合物数',ylabel='相对距离改善');fig.legend(handles=[Line2D([],[],marker='o',ls='',c=C[k],label='ABC'[k]) for k in range(3)]+[Line2D([],[],marker=m,ls='',c='.3',label=str(s)) for m,s in zip(['o','s'],sorted(d.seed.unique()))],loc='outside lower center',ncol=5,frameon=False);labels(axs);save(fig,10)
def run(n):
 if n==9:
  import sys,shutil
  sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
  import revision_structures
  revision_structures.figS09()
  O.mkdir(parents=True,exist_ok=True)
  for ext in ['png','svg','pdf']:
   shutil.copyfile(Path(__file__).resolve().parents[2]/f'figures/supplement09.{ext}',O/f'supplement09.{ext}')
 else:globals()[f'fig{n:02}']()
