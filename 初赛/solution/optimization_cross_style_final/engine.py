"""Fold-local, fail-closed common evaluator for all cross-style candidates."""
from pathlib import Path
import hashlib,json,time
import joblib,numpy as np,pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
import q3
import methods
from data import load_data,ARTIFACTS

TOL=1e-8;N=600;RISK={x.lower() for x in q3.SENSORY_DEFECTS}

# 只用当前外层训练折拟合填补、距离及可信域参数。
def fold_context(d,pair,fold):
 X=d['X_raw'];styles=d['styles'].astype(str);names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);st=styles[tr];source_style,target_style=pair
 if source_style==target_style:raise ValueError('source and target styles must differ')
 src=st==source_style;tgt=st==target_style
 if src.sum()<2 or tgt.sum()<2:raise ValueError('Insufficient fold training source/target style')
 indices=[]
 for f in q3.DEFECTS:
  hits=[j for j,n in enumerate(names) if n.casefold()==f.casefold()]
  if len(hits)!=1:raise ValueError(f'chemical field not unique: {f}')
  indices.append(hits[0])
 riskids=[j for j,t in enumerate(targets) if t.lower() in RISK]
 if len(riskids)!=5 or {targets[i].lower() for i in riskids}!=RISK:raise ValueError('five Q1 risk targets must exist exactly once')
 internal=np.asarray(q3._role_indices(names,'internal_standard'),int);_,derived_all=q3._derived_spec(names)
 select=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=select[(select.outer_fold==fold)&select.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(train,names,sorted(set(derived_all+internal.tolist())),choice)
 # Internal standards and selected derived reconstructions are not movable;
 # additional explicitly immutable roles are honored when present.
 table=pd.read_csv(Path(__file__).resolve().parents[1]/'tables/feature_dictionary.csv');immutable_names=set(table.loc[table.role.fillna('').str.lower().isin(['immutable','fixed','non_modifiable']),'field_name'].astype(str));immutable=np.asarray([j for j,n in enumerate(names) if n in immutable_names],int)
 fixed=np.unique(np.r_[internal,immutable]).astype(int);free=np.ones(len(names),bool);free[fixed]=False;free[list(derived)]=False;transfer=np.asarray([j for j in range(len(names)) if j not in set(fixed)],int);transfer_free=free[transfer];xref=train[:,transfer];zref=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zref[src],zref[tgt],zref,q3.OUTER_TRANSFER_KAPPA);eig=np.linalg.eigvalsh((par['cov_target']+par['cov_target'].T)/2)
 if eig.min()<=0:raise ValueError('target covariance is not positive definite')
 precision=q3._matrix_power_spd(par['cov_target'],-1.);scaler=StandardScaler().fit(train[:,transfer]);pca=PCA(n_components=min(10,len(train)-1,len(transfer)),svd_solver='full').fit(scaler.transform(train[:,transfer]));pc=pca.transform(scaler.transform(train[:,transfer]));nn=NearestNeighbors(n_neighbors=2).fit(pc);nnlim=float(np.quantile(nn.kneighbors(pc)[0][:,1],.95));lw=LedoitWolf().fit(pc);delta=pc-lw.location_;mlim=float(np.quantile(np.einsum('ij,jk,ik->i',delta,lw.precision_,delta),.975));predictor=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib')
 return {'data':d,'pair':pair,'fold':fold,'tr':tr,'te':te,'train':train,'med':med,'names':names,'targets':targets,'riskids':riskids,'chemical_indices':indices,'internal':internal,'immutable':immutable,'fixed':fixed,'derived':derived,'free':free,'transfer':transfer,'transfer_free':transfer_free,'xref':xref,'params':par,'target_train':train[tgt],'source_train':train[src],'scale':q3._training_scale(train),'precision':precision,'scaler':scaler,'pca':pca,'nn':nn,'nn_limit':nnlim,'lw':lw,'maha_limit':mlim,'lower':np.quantile(train,.005,axis=0),'upper':np.quantile(train,.995,axis=0),'predictor':predictor,'target_cov_min_eigenvalue':float(eig.min()),'predictor_path':str(ARTIFACTS/f'q1_outer{fold}.joblib')}

# 确认源样本属于当前测试折，再统一评估各方法候选。
def evaluate(ctx,source_idx,method,seed,outdir):
 started=time.perf_counter();d=ctx['data'];X=d['X_raw'];beers=d['beers'];styles=d['styles'].astype(str)
 if source_idx not in ctx['te'] or source_idx in ctx['tr'] or styles[source_idx]!=ctx['pair'][0]:raise ValueError('source must belong to this pair source style and held-out fold')
 source=np.where(np.isfinite(X[source_idx]),X[source_idx],ctx['med']);orig=X[source_idx];beer=int(beers[source_idx]);ctx=dict(ctx,beer=beer);chosen_seed=int(seed+(ctx['fold']+1)*10000+beer);generated,meta,proposal_diag=methods.proposals(method,source,ctx,chosen_seed)
 if generated.shape!=(599,len(source)) or len(meta)!=599:raise ValueError('proposal budget mismatch')
 # 源样本作为第零个锚点，候选先受训练范围与不可修改字段限制。
 raw_candidates=np.vstack([source,generated]);lo=np.minimum(ctx['lower'],source);hi=np.maximum(ctx['upper'],source);moved=np.clip(raw_candidates,lo,hi);moved[:,~ctx['free']]=source[~ctx['free']];src=np.repeat(source[None,:],N,axis=0);org=np.repeat(orig[None,:],N,axis=0)
 strict,_,_=q3._constrain_transfer(src,moved,ctx['names'],q3._threshold_info(ctx['names']),np.repeat(beer,N),marginal_x=ctx['train'],source_original=org,imputation_median=ctx['med'],imputation_scope=f"outer_fold_{ctx['fold']}_train")
 final=q3._apply_selected_derived(strict,ctx['derived']);srcfit=q3._apply_selected_derived(source[None,:],ctx['derived'])
 for j in ctx['derived']:final[:,j]+=source[j]-srcfit[0,j]
 final[:,ctx['fixed']]=source[ctx['fixed']]
 if not np.isfinite(final).all():raise ValueError('nonfinite repaired input')
 if np.max(np.abs(final[0]-source))>TOL:raise ValueError('anchor was changed by shared repair')
 # 分批调用同一外层折预测器，并核对每行预测及上界。
 calls=0;actual_rows=0;means=[];uppers=[]
 for k in range(0,N,64):
  batch=final[k:k+64];bundle=q3._prediction_bundle(ctx['predictor'],batch);raw,upper,aware=q3._prediction_guard_from_bundle(bundle);calls+=1;actual_rows+=len(batch)
  if not aware or not np.isfinite(raw).all() or not np.isfinite(upper).all() or raw.shape!=(len(batch),len(ctx['targets'])) or upper.shape!=raw.shape:raise ValueError('Q1 raw/upper missing, nonfinite or wrong shape')
  means.append(raw);uppers.append(upper)
 raw=np.vstack(means);upper=np.vstack(uppers)
 if actual_rows!=N:raise ValueError('Q1 scored row budget exceeded')
 # 相对源锚点检查化学变化、感官均值和上界及固定字段。
 rd=raw[:,ctx['riskids']]-raw[0,ctx['riskids']];ud=upper[:,ctx['riskids']]-upper[0,ctx['riskids']];chem=np.column_stack([final[:,j]-source[j] for j in ctx['chemical_indices']]);fixederr=np.max(np.abs(final[:,ctx['fixed']]-source[ctx['fixed']]),axis=1) if len(ctx['fixed']) else np.zeros(N);reconstructed=q3._apply_selected_derived(final,ctx['derived']);derr=np.zeros(N)
 for j in ctx['derived']:derr=np.maximum(derr,np.abs((final[:,j]-reconstructed[:,j])-(source[j]-srcfit[0,j])))
 v_chem=(chem>TOL).sum(axis=1);v_raw=(rd>TOL).sum(axis=1);v_upper=(ud>TOL).sum(axis=1);strict=(v_chem==0)&(v_raw==0)&(v_upper==0)&(fixederr<=TOL)&(derr<=TOL);movement=np.mean(np.abs(final-src)/ctx['scale'],axis=1);nonzero=np.max(np.abs(final-src),axis=1)>TOL;movement_pass=movement>=.01
 z=q3._empirical_to_gaussian(final[:,ctx['transfer']],ctx['xref']);delta=z-ctx['params']['mu_target'];dist=np.sqrt(np.maximum(np.einsum('ni,ij,nj->n',delta,ctx['precision'],delta),0));gain=dist[0]-dist;pc=ctx['pca'].transform(ctx['scaler'].transform(final[:,ctx['transfer']]));nn_d=ctx['nn'].kneighbors(pc,n_neighbors=1)[0][:,0];dif=pc-ctx['lw'].location_;md=np.einsum('ij,jk,ik->i',dif,ctx['lw'].precision_,dif);inbounds=((final>=lo-TOL)&(final<=hi+TOL)).all(axis=1);trust=(nn_d<=ctx['nn_limit']+TOL)&(md<=ctx['maha_limit']+TOL)&inbounds;eligible=strict&trust&movement_pass&(gain>TOL);eligible[0]=False
 # 只在通过约束且改善目标距离的候选中选取；无候选时回退源样本。
 best=min(np.flatnonzero(eligible),key=lambda i:(float(dist[i]),float(movement[i]),int(i))) if eligible.any() else 0
 for i,m in enumerate(meta,1):
  m['native_candidate_id']=m.pop('candidate_id',i-1);m['ledger_candidate_id']=i
 meta=[{'phase':'source_anchor','native_candidate_id':-1,'ledger_candidate_id':0}]+meta
 cols={'candidate_id':np.arange(N),'phase':[m.get('phase','native_legacy') for m in meta],'metadata_json':[json.dumps(m,ensure_ascii=False,sort_keys=True) for m in meta],'is_anchor':np.arange(N)==0,'nonzero':nonzero,'movement_pass':movement_pass,'strict_proxy':strict,'trust_pass':trust,'strict_trust':strict&trust,'strict_trust_distance':eligible,'chemical_violation_count':v_chem,'mean_violation_count':v_raw,'upper_violation_count':v_upper,'fixed_max_error':fixederr,'derived_max_error':derr,'movement':movement,'max_scaled_change':np.max(np.abs(final-src)/ctx['scale'],axis=1),'n_changed_features':np.sum(np.abs(final-src)>TOL,axis=1),'distance':dist,'distance_gain':gain,'nn_distance':nn_d,'nn_limit':ctx['nn_limit'],'mahalanobis_sq':md,'mahalanobis_sq_limit':ctx['maha_limit'],'within_bounds':inbounds}
 for k,j in enumerate(ctx['riskids']):cols['raw_delta_'+ctx['targets'][j]]=rd[:,k];cols['upper_delta_'+ctx['targets'][j]]=ud[:,k]
 for k,n in enumerate(q3.DEFECTS):cols['chemical_delta_'+n]=chem[:,k]
 frame=pd.DataFrame(cols);outdir.mkdir(parents=True,exist_ok=True);frame.to_csv(outdir/'candidates.csv',index=False);np.savez_compressed(outdir/'arrays.npz',spectra=final,raw=raw,upper=upper,source_original=orig,source_filled=source,feature_names=ctx['names'],target_names=ctx['targets']);missing=ctx['names'][~np.isfinite(orig)].tolist();unique=len(np.unique(final,axis=0));metadata={'pair':list(ctx['pair']),'fold':ctx['fold'],'source_index':int(source_idx),'beer':beer,'method':method,'global_seed':int(seed),'source_seed':chosen_seed,'n_candidates':N,'anchor_rows':1,'proposal_rows':599,'logical_rows':N,'unique_exact_spectra':unique,'q1_cache_hits':0,'actual_q1_predict_rows':actual_rows,'actual_q1_predict_calls':calls,'independent_verification_rows':0,'best_candidate_id':int(best),'best_nonzero':bool(best!=0),'fallback_source':bool(best==0),'distance_gain':float(gain[best]) if best else 0.,'source_trust_pass':bool(trust[0]),'source_missing_features':missing,'feature_source_is_imputed':bool(len(missing)>0),'four_source_missing':{f:bool(not np.isfinite(orig[j])) for f,j in zip(q3.DEFECTS,ctx['chemical_indices'])},'target_cov_min_eigenvalue':ctx['target_cov_min_eigenvalue'],'fold_model_sha256':hashlib.sha256(Path(ctx['predictor_path']).read_bytes()).hexdigest(),'splits_sha256':hashlib.sha256((ARTIFACTS/'splits.npz').read_bytes()).hexdigest(),'source_4vg_matches_inferred_floor':bool(np.isfinite(orig[q3._find_feature(ctx['names'],'X4VG')]) and abs(orig[q3._find_feature(ctx['names'],'X4VG')]-np.log10(.009701583345085071))<=1e-8),'proposal':proposal_diag,'elapsed_seconds':time.perf_counter()-started,'train_indices':ctx['tr'].tolist(),'test_indices':ctx['te'].tolist()}
 (outdir/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8');return metadata
