"""V4 exploratory comparison: same-fit selectors and strictly held-out outer checks."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import json,time,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd,shap
from joblib import Parallel,delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error
import q2_optimize_v3 as old

OUT=Path(__file__).parent/'optimization_v4'/'q2'; OUT.mkdir(parents=True,exist_ok=True)
V3=old.OUT; TREES=80; PERMS=3; METHODS=['mdi','score_two','skill_positive_perm']; BASE_SEED=4839201

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def normal(a):
 a=np.maximum(a,0); den=a.sum(axis=-1,keepdims=True)
 return np.divide(a,den,out=np.zeros_like(a,dtype=float),where=den>0)

# 归一化重要性后，按袋外预测能力加权组合指标。
def scores(m,s,p,skill):
 mm,ss,pp=normal(m),normal(s),normal(p)
 return np.stack([mm,(mm+ss)/2,(mm+ss+np.clip(skill,0,1)[...,None]*pp)/(2+np.clip(skill,0,1)[...,None])],axis=0)

# 按风格分层抽样，并记录袋外样本。
def draw_for(styles,scope,rep):
 rng=np.random.default_rng(BASE_SEED+scope*100003+rep)
 groups=[np.flatnonzero(styles==s) for s in np.unique(styles)]
 draw=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]); oob=np.setdiff1d(np.arange(len(styles)),np.unique(draw))
 return draw.astype('int32'),oob.astype('int32')

# 用抽样数据的中位数填补训练与袋外输入。
def fit_rep(scope,rep,x,y,styles,names,cidx,ids):
 draw,oob=draw_for(styles,scope,rep)
 xdraw=pd.DataFrame(x[draw],columns=names); med=xdraw.median().fillna(0)
 a=xdraw.fillna(med).to_numpy(); b=pd.DataFrame(x[oob],columns=names).fillna(med).to_numpy()
 nt=y.shape[1]; nc=len(cidx); m=np.zeros((nt,nc),'f'); sh=m.copy(); pm=m.copy(); skill=np.zeros(nt,'f')
 rng=np.random.default_rng(BASE_SEED+10000019+scope*100003+rep)
 groups=[np.flatnonzero(styles[oob]==s) for s in np.unique(styles[oob])]
 for ti in range(nt):
  seed=BASE_SEED+20000000+scope*1000000+rep*100+ids[ti]
  model=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1)
  model.fit(a,y[draw,ti]); pred=model.predict(b); yt=y[oob,ti]; mse=mean_squared_error(yt,pred)
  base=np.array([y[draw[styles[draw]==s],ti].mean() for s in styles[oob]])
  bm=mean_squared_error(yt,base); skill[ti]=1-mse/max(bm,1e-12)
  m[ti]=model.feature_importances_[cidx]; sh[ti]=np.abs(shap.TreeExplainer(model).shap_values(b,check_additivity=False)).mean(axis=0)[cidx]
  for start in range(0,nc,20):
   columns=cidx[start:start+20]; copies=[]
   for col in columns:
    for _ in range(PERMS):
     bb=b.copy()
     for group in groups:
      if len(group)>1:bb[group,col]=bb[rng.permutation(group),col]
     copies.append(bb)
   pp=model.predict(np.vstack(copies)).reshape(len(columns),PERMS,len(oob))
   pm[ti,start:start+len(columns)]=np.mean((pp-yt[None,None,:])**2,axis=(1,2))-mse
 return {'draw':draw,'oob':oob,'mdi':m,'shap':sh,'perm':pm,'skill':skill}

def diagnostic(cidx,targets):
 with np.load(V3/'bootstrap_evidence_v3.npz') as z:
  m=z['mdi'][:,:,cidx]; sh=z['tree_shap'][:,:,cidx]; p=z['permutation_mse_delta']
 rows=[]
 for ti,t in enumerate(targets):
  corr=[]
  for a,b in ((m[:,ti,:],sh[:,ti,:]),(m[:,ti,:],p[:,ti,:]),(sh[:,ti,:],p[:,ti,:])):
   ar=np.argsort(np.argsort(a,axis=1),axis=1);br=np.argsort(np.argsort(b,axis=1),axis=1)
   corr.append(float(np.mean([np.corrcoef(u,v)[0,1] for u,v in zip(ar,br)])))
  rows.append(dict(target=t,positive_perm_fraction=float((p[:,ti,:]>0).mean()),negative_perm_fraction=float((p[:,ti,:]<0).mean()),mdi_shap_rank_corr=corr[0],mdi_perm_rank_corr=corr[1],shap_perm_rank_corr=corr[2]))
 pd.DataFrame(rows).to_csv(OUT/'v3_diagnostic.csv',index=False)

# 按范围及重复编号保存并复用已完成的计算。
def checkpoint(scope,rep,idx,x,y,styles,names,cidx,ids):
 p=OUT/f'checkpoint_{scope}_{rep:03}.npz'
 if p.exists():return p.name
 r=fit_rep(scope,rep,x[idx],y[idx],styles[idx],names,cidx,ids)
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,scope_rows=idx,**r);tmp.replace(p);return p.name

def run_reps(scope,idx,n,x,y,styles,names,cidx,ids,workers):
 for start in range(0,n,6):
  completed=Parallel(n_jobs=workers,backend='loky')(delayed(checkpoint)(scope,r,idx,x,y,styles,names,cidx,ids) for r in range(start,min(n,start+6)))
  (OUT/'progress.json').write_text(json.dumps({'status':'running','scope':scope,'completed':min(n,start+6),'total':n,'updated':time.strftime('%Y-%m-%d %H:%M:%S'),'workers':workers,'trees':TREES}),encoding='utf-8')
  print('scope',scope,'completed',min(n,start+6),'of',n,flush=True)

def read_reps(scope,n):
 rows=[]
 for r in range(n):
  with np.load(OUT/f'checkpoint_{scope}_{r:03}.npz') as z:rows.append({k:z[k].copy() for k in z.files})
 return rows

# 从各次重复的组合得分中提取候选排序。
def top_rows(reps):
 m=np.stack([r['mdi'] for r in reps]);sh=np.stack([r['shap'] for r in reps]);p=np.stack([r['perm'] for r in reps]);skill=np.stack([r['skill'] for r in reps]);sc=scores(m,sh,p,skill)
 return np.argsort(-sc,axis=-1,kind='stable')[:,:,:,:3],sc

# 在外层训练折拟合完整模型和候选子集模型。
def fit_outer(fold,train,test,x,y,styles,names,cidx,choices,ids):
 # One common 80-tree full-model fit and three 80-tree top3 refits per target/fold.
 res=[]; style_idx=np.array([i for i,n in enumerate(names) if n.startswith('style_')])
 for ti in range(y.shape[1]):
  for mi,method in enumerate(METHODS+['full']):
   cols=np.r_[cidx[choices[mi,ti]],style_idx] if mi<3 else np.arange(x.shape[1])
   aa=pd.DataFrame(x[train][:,cols]); med=aa.median().fillna(0); a=aa.fillna(med).to_numpy(); b=pd.DataFrame(x[test][:,cols]).fillna(med).to_numpy()
   seed=BASE_SEED+50000000+fold*100000+ids[ti]*10+mi
   model=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1).fit(a,y[train,ti]);pred=model.predict(b)
   baseline=np.array([y[train[styles[train]==s],ti].mean() for s in styles[test]])
   res.extend({'fold':fold,'target_index':ids[ti],'method':method,'row':int(row),'observed':float(val),'predicted':float(yp),'style_baseline':float(bp)} for row,val,yp,bp in zip(test,y[test,ti],pred,baseline))
 return res

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--workers',type=int,default=6); args=parser.parse_args()
 started=time.perf_counter(); x,y,styles,candidates,metadata,modules=old._load();names=list(x.columns);targets=list(y.columns);cidx=np.array([names.index(c) for c in candidates]);xa=x.to_numpy(float);ya=y.to_numpy(float);ids=list(range(len(targets)))
 if args.pilot:
  t=time.perf_counter(); results=Parallel(n_jobs=4)(delayed(fit_rep)(0,r,xa,ya[:,:5],styles,names,cidx,list(range(5))) for r in range(4)); assert all(z['mdi'].shape==(5,217) for z in results); elapsed=time.perf_counter()-t; (OUT/'pilot.json').write_text(json.dumps({'seconds_4rep_5targets_4workers':elapsed,'estimated_seconds_120rep_50targets_6workers':elapsed*300*4/6,'oob_counts':[len(a['oob']) for a in results]},indent=2),encoding='utf-8');print((OUT/'pilot.json').read_text());return
 before={str(p):digest(p) for p in [V3/'summary.json',V3/'bootstrap_evidence_v3.npz',V3/'q2_top3_consensus.csv']};diagnostic(cidx,targets)
 splits=np.load(Path(__file__).parent/'artifacts'/'splits.npz'); idx=np.arange(len(x)); run_reps(0,idx,60,xa,ya,styles,names,cidx,ids,args.workers)
 for f in range(3):run_reps(f+1,splits[f'train_{f}'],20,xa,ya,styles,names,cidx,ids,args.workers)
 full=read_reps(0,60); chosen,sc=top_rows(full); rows=[]
 for mi,method in enumerate(METHODS):
  for ti,t in enumerate(targets):
   sets=[set(z) for z in chosen[mi,:,ti]];js=[len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[i+1:]]
   rows.append({'method':method,'target':t,'mean_pairwise_jaccard':float(np.mean(js))})
 pd.DataFrame(rows).to_csv(OUT/'independent_seed_stability.csv',index=False)
 alltop=[]; evidence=[]
 for mi,method in enumerate(METHODS):
  freq=np.stack([(chosen[mi]==j).any(axis=-1).mean(axis=0) for j in range(len(candidates))],axis=1)
  avgrank=np.argsort(np.argsort(-sc[mi],axis=-1,kind='stable'),axis=-1,kind='stable').mean(axis=0)
  for ti,t in enumerate(targets):
   selected=np.argsort(avgrank[ti],kind='stable')[:3]
   for j,c in enumerate(candidates):evidence.append({'method':method,'target':t,'feature':c,'display_name':metadata.loc[c,'display_name'],'module':modules[c],'selection_frequency':float(freq[ti,j]),'mean_rank':float(avgrank[ti,j])})
   for rank,j in enumerate(selected,1):alltop.append({'method':method,'target':t,'rank':rank,'feature':candidates[j],'selection_frequency':float(freq[ti,j])})
 pd.DataFrame(evidence).to_csv(OUT/'all_candidate_evidence.csv',index=False);pd.DataFrame(alltop).to_csv(OUT/'final_top3.csv',index=False)
 outer=[]; choices_rows=[]
 for f in range(3):
  reps=read_reps(f+1,20); _,scf=top_rows(reps); ranks=np.argsort(np.argsort(-scf,axis=-1,kind='stable'),axis=-1,kind='stable').mean(axis=1); choices=np.argsort(ranks,axis=-1,kind='stable')[:,:,:3]
  for mi,method in enumerate(METHODS):
   for ti,t in enumerate(targets):
    for rank,j in enumerate(choices[mi,ti],1):choices_rows.append({'fold':f,'method':method,'target':t,'rank':rank,'feature':candidates[j]})
  train,test=splits[f'train_{f}'],splits[f'test_{f}']; chunks=Parallel(n_jobs=args.workers)(delayed(fit_outer)(f,train,test,xa,ya[:,[ti]],styles,names,cidx,choices[:,[ti]], [ti]) for ti in range(len(targets)))
  for chunk in chunks:outer.extend(chunk)
 pd.DataFrame(choices_rows).to_csv(OUT/'outer_fold_top3.csv',index=False); oo=pd.DataFrame(outer);oo['target']=oo.target_index.map(dict(enumerate(targets)));oo.to_csv(OUT/'outer_predictions.csv',index=False)
 metrics=[]
 for (method,t),g in oo.groupby(['method','target']):
  mse=mean_squared_error(g.observed,g.predicted); base=mean_squared_error(g.observed,g.style_baseline);metrics.append({'method':method,'target':t,'mse':mse,'incremental_skill':1-mse/max(base,1e-12),'style_mse':base})
 met=pd.DataFrame(metrics);met.to_csv(OUT/'outer_metrics.csv',index=False)
 after={str(p):digest(p) for p in [V3/'summary.json',V3/'bootstrap_evidence_v3.npz',V3/'q2_top3_consensus.csv']};assert before==after
 summary={'status':'computed_pending_verification','trees':TREES,'n_full_reps':60,'n_outer_train_reps_per_fold':20,'n_targets':50,'n_candidates':217,'seed_base':BASE_SEED,'methods':METHODS,'mean_jaccard':pd.DataFrame(rows).groupby('method').mean_pairwise_jaccard.mean().to_dict(),'median_outer_skill':met.groupby('method').incremental_skill.median().to_dict(),'v3_unchanged':before==after,'runtime_seconds':time.perf_counter()-started,'caveats':['new seed resamples share same 250 beers','outer fold is not independent external cohort','style-conditional permutation is not conditional on all chemical predictors','all rules exploratory after V3 outcomes']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');(OUT/'progress.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
