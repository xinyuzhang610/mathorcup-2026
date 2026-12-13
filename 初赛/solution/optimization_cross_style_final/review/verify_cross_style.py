"""Independent post-selection audit; reads fitted fold states and never fits models."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd,joblib
SOL=Path(__file__).resolve().parents[2];sys.path.insert(0,str(SOL));import q3
from data import load_data,ARTIFACTS
TOL=1e-8

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# 按指定容差检查重算值与保存值是否一致。
def check_close(label,x,y,atol=1e-7):
 if not np.allclose(x,y,atol=atol,rtol=1e-9,equal_nan=False):raise AssertionError(label+' mismatch max '+str(np.max(np.abs(np.asarray(x)-np.asarray(y)))))
# 检查数据划分、保存状态及候选结果，并重放已拟合模型。
def run(root,smoke_full):
 manifest=json.loads((root/'job_manifest.json').read_text(encoding='utf-8'))
 provenance_file=root/'provenance.json'
 if provenance_file.exists():
  provenance=json.loads(provenance_file.read_text(encoding='utf-8'))
  for name,expected in provenance['code_sha256'].items():assert sha(root/('snapshot_'+name))==expected
  assert sha(root.parent/'protocol_v2.json')==provenance['protocol_sha256']
 d=load_data();X=np.asarray(d['X_raw'],float);styles=d['styles'].astype(str);beers=d['beers'];results=[];states={};preds={};seen=set();q1_replay_rows=0
 if root.name=='results':
  protocol=json.loads((root.parent/'protocol_final.json').read_text(encoding='utf-8'));complete=json.loads((root/'complete.json').read_text(encoding='utf-8'));assert complete['status'] in ('complete','complete_recovered') and complete['jobs']==protocol['n_source_method_seed_jobs']==258 and complete['q1_predict_rows']==protocol['search_q1_total_rows']==154800
  if complete['status']=='complete_recovered':assert complete.get('q1_rows_during_recovery')==0 and complete.get('original_run_stalled') is True
  assert sha(root.parent/'SPEC.md')==protocol['scope_sha256'] and sha(root.parent/'preflight'/'summary.json')==protocol['preflight_sha256'] and sha(root.parent/'preflight'/'frozen_prior_controls.json')==protocol['prior_controls_manifest_sha256']
  q1manifest=json.loads((SOL/'optimization_v3'/'verification'/'q1_frozen_manifest.json').read_text(encoding='utf-8'));assert all(sha(SOL/e['file'])==e['sha256'] for e in q1manifest)
  oldcontrols=json.loads((root.parent/'preflight'/'frozen_prior_controls.json').read_text(encoding='utf-8'));assert all(sha(e['path'])==e['sha256'] for e in oldcontrols)
  for name,h in protocol['code_sha256'].items():assert sha(root.parent/name)==h and sha(root.parent/'smoke_v2'/('snapshot_'+name))==h
  splits0=np.load(ARTIFACTS/'splits.npz');expected=set()
  for pair in protocol['pairs']:
   for seed in protocol['seeds']:
    for fold in range(3):
     for i in splits0[f'test_{fold}']:
      if styles[i]==pair['source']:
       for method in protocol['methods']:expected.add(((pair['source'],pair['target']),fold,int(i),method,int(seed)))
  assert len(expected)==258
 for meta in manifest['jobs_detail']:
  # 核对样本确属测试折，并验证划分与保存状态的哈希。
  path=Path(meta['directory']);key=(tuple(meta['pair']),int(meta['fold']),int(meta['source_index']),str(meta['method']),int(meta['global_seed']));assert key not in seen;seen.add(key);train=np.asarray(meta['train_indices']);test=np.asarray(meta['test_indices']);idx=int(meta['source_index']);assert idx in test and idx not in train and styles[idx]==meta['pair'][0] and meta['pair'][0]!=meta['pair'][1] and int(beers[idx])==int(meta['beer']);assert sha(ARTIFACTS/'splits.npz')==meta['splits_sha256'];splits=np.load(ARTIFACTS/'splits.npz');assert np.array_equal(train,splits[f"train_{meta['fold']}"]) and np.array_equal(test,splits[f"test_{meta['fold']}"])
  statepath=Path(meta['fold_state_path']);assert sha(statepath)==meta['fold_state_sha256'];
  if str(statepath) not in states:states[str(statepath)]=joblib.load(statepath)
  state=states[str(statepath)];med=np.nanmedian(X[train],axis=0);med=np.where(np.isfinite(med),med,0.);train_imputed=np.where(np.isfinite(X[train]),X[train],med);check_close('train-only median',state['med'],med);check_close('train-only X',state['train'],train_imputed);check_close('train-only scale',state['scale'],q3._training_scale(train_imputed));check_close('training empirical reference',state['xref'],train_imputed[:,state['transfer']]);assert tuple(state['pair'])==tuple(meta['pair']) and state['fold']==meta['fold'] and np.array_equal(state['tr'],train) and np.array_equal(state['te'],test)
  modelpath=Path(state['predictor_path']);assert sha(modelpath)==meta['fold_model_sha256'];
  with np.load(path/'arrays.npz') as z: arrays={k:z[k].copy() for k in z.files}
  # 验证候选账本、源锚点及实际预测行数。
  v=arrays['spectra'];raw=arrays['raw'];up=arrays['upper'];src=arrays['source_filled'];orig=arrays['source_original'];names=arrays['feature_names'];targets=arrays['target_names'];f=pd.read_csv(path/'candidates.csv');assert v.shape==(600,len(names)) and raw.shape==up.shape==(600,len(targets)) and len(f)==600 and np.array_equal(f.candidate_id,np.arange(600));assert np.isfinite(v).all() and np.isfinite(raw).all() and np.isfinite(up).all();assert np.array_equal(orig,X[idx],equal_nan=True);check_close('source imputation',src,np.where(np.isfinite(orig),orig,state['med']));check_close('source anchor',v[0],src);assert int(f.is_anchor.sum())==1 and bool(f.is_anchor.iloc[0]);assert meta['anchor_rows']==1 and meta['proposal_rows']==599 and meta['actual_q1_predict_rows']==600 and meta['logical_rows']==600 and meta['q1_cache_hits']==0;assert len(np.unique(v,axis=0))==meta['unique_exact_spectra'];
  for i,m in enumerate(f.metadata_json):
   o=json.loads(m);assert o['ledger_candidate_id']==i
  ci=state['chemical_indices'];ri=state['riskids'];fixed=state['fixed'];dr=raw[:,ri]-raw[0,ri];du=up[:,ri]-up[0,ri];dc=v[:,ci]-src[ci];vc=(dc>TOL).sum(1);vr=(dr>TOL).sum(1);vu=(du>TOL).sum(1);fe=np.max(abs(v[:,fixed]-src[fixed]),axis=1) if len(fixed) else np.zeros(600);reb=q3._apply_selected_derived(v,state['derived']);sourcefit=q3._apply_selected_derived(src[None,:],state['derived']);de=np.zeros(600)
  for j in state['derived']:de=np.maximum(de,abs((v[:,j]-reb[:,j])-(src[j]-sourcefit[0,j])))
  # 独立重算约束、可信域与目标距离后复核端点。
  movement=np.mean(abs(v-src)/state['scale'],axis=1);z=q3._empirical_to_gaussian(v[:,state['transfer']],state['xref']);delta=z-state['params']['mu_target'];dist=np.sqrt(np.maximum(np.einsum('ni,ij,nj->n',delta,state['precision'],delta),0));gain=dist[0]-dist;pc=state['pca'].transform(state['scaler'].transform(v[:,state['transfer']]));nn=state['nn'].kneighbors(pc,n_neighbors=1)[0][:,0];dd=pc-state['lw'].location_;md=np.einsum('ij,jk,ik->i',dd,state['lw'].precision_,dd);lo=np.minimum(state['lower'],src);hi=np.maximum(state['upper'],src);bounds=((v>=lo-TOL)&(v<=hi+TOL)).all(1);strict=(vc==0)&(vr==0)&(vu==0)&(fe<=TOL)&(de<=TOL);trust=(nn<=state['nn_limit']+TOL)&(md<=state['maha_limit']+TOL)&bounds;eligible=strict&trust&(movement>=.01)&(gain>TOL);eligible[0]=False
  for name,a in [('chemical_violation_count',vc),('mean_violation_count',vr),('upper_violation_count',vu),('fixed_max_error',fe),('derived_max_error',de),('movement',movement),('distance',dist),('distance_gain',gain),('nn_distance',nn),('mahalanobis_sq',md),('within_bounds',bounds),('strict_proxy',strict),('trust_pass',trust),('strict_trust',strict&trust),('movement_pass',movement>=.01),('nonzero',(abs(v-src).max(axis=1)>TOL)),('strict_trust_distance',eligible)]:check_close(name,f[name],a)
  for k,j in enumerate(ri):check_close('raw delta',f['raw_delta_'+str(targets[j])],dr[:,k]);check_close('upper delta',f['upper_delta_'+str(targets[j])],du[:,k])
  for k,n in enumerate(q3.DEFECTS):check_close('chem delta',f['chemical_delta_'+n],dc[:,k])
  best=min(np.flatnonzero(eligible),key=lambda i:(float(dist[i]),float(movement[i]),int(i))) if eligible.any() else 0;assert best==int(meta['best_candidate_id']) and bool(best==0)==bool(meta['fallback_source']);
  if str(modelpath) not in preds:preds[str(modelpath)]=joblib.load(modelpath)
  # 重放冻结的预测模型；复核调用单独计数。
  model=preds[str(modelpath)];idxs=np.arange(600) if smoke_full else np.array([0,best],dtype=int);bundle=q3._prediction_bundle(model,v[idxs]);a,b,aware=q3._prediction_guard_from_bundle(bundle);assert aware and np.isfinite(a).all() and np.isfinite(b).all();check_close('actual Q1 raw',a,raw[idxs],1e-9);check_close('actual Q1 upper',b,up[idxs],1e-9);q1_replay_rows+=len(idxs)
  results.append({'directory':str(path),'pair':meta['pair'],'fold':meta['fold'],'beer':meta['beer'],'seed':meta['global_seed'],'method':meta['method'],'best_candidate_id':int(best),'replayed_q1_rows':len(idxs),'unique_exact_spectra':meta['unique_exact_spectra'],'source_missing_chemical':meta['four_source_missing'],'endpoint_changed_feature_count':int((abs(v[int(best)]-src)>TOL).sum()),'endpoint_max_abs_training_scale_movement':float((abs(v[int(best)]-src)/state['scale']).max()),'endpoint_mean_abs_training_scale_movement':float((abs(v[int(best)]-src)/state['scale']).mean())})
 assert len(results)==manifest['jobs'] and sum(j['actual_q1_predict_rows'] for j in manifest['jobs_detail'])==600*len(results)
 if root.name=='results':assert seen==expected and q1_replay_rows==516
 bpath=root/'style_B_audit.csv'
 if not bpath.exists():raise FileNotFoundError('B audit missing; only search completed')
 if bpath.exists():
  bt=pd.read_csv(bpath);assert len(bt)==len(results) and not bt.directory.duplicated().any();index={j['directory']:j for j in manifest['jobs_detail']}; bstates={}
  for _,row in bt.iterrows():
   meta=index[row.directory];path=Path(row.b_state_path);assert sha(path)==row.b_state_sha256
   if str(path) not in bstates:bstates[str(path)]=joblib.load(path)
   state=bstates[str(path)];context=states[str(Path(meta['fold_state_path']))];assert tuple(state['pair'])==tuple(meta['pair']) and state['fold']==meta['fold'] and np.array_equal(state['fold_train_indices'],meta['train_indices'])
   expectedfit=np.asarray(meta['train_indices'])[np.isin(styles[np.asarray(meta['train_indices'])],meta['pair'])];assert np.array_equal(state['fit_train_indices'],expectedfit)
   targetmask=styles[np.asarray(meta['train_indices'])]==meta['pair'][1];target_scores=state['model'].decision_function(context['train'][targetmask]);check_close('B training scores',target_scores,state['target_training_scores'],1e-10)
   with np.load(Path(row.directory)/'arrays.npz') as z:src=z['source_filled'];dst=z['spectra'][int(meta['best_candidate_id'])]
   score=state['model'].decision_function(np.vstack([src,dst]));check_close('B source after score',score,[row.style_b_source,row.style_b_after],1e-10);check_close('B change',score[1]-score[0],row.style_b_gain,1e-10);check_close('B target percentile',np.mean(target_scores<=score[1]),row.target_train_score_percentile,1e-10);check_close('B cv summary',np.mean(state['cv_balanced_scores']),row.style_b_cv_balanced_mean,1e-10)
   assert bool(row.style_b_same_direction)==bool(meta['best_candidate_id']!=0 and score[1]-score[0]>TOL)
 return {'status':'passed','scope':'post-selection independent replay; not used for endpoint selection; movement measures do not establish brewing feasibility','completion_status':complete['status'] if root.name=='results' else 'smoke_complete','jobs':len(results),'candidate_rows_recomputed':600*len(results),'search_q1_rows_reported':sum(j['actual_q1_predict_rows'] for j in manifest['jobs_detail']),'audit_q1_replay_rows_separate':q1_replay_rows,'checks':['protocol, Q1 frozen manifest, prior-control and code snapshot hashes; fold/test source boundaries','all 600 row identities/actual-budget metadata and uniqueness','raw and upper finite and all 4 chemical / 10 Q1 risk deltas','fixed/derived reconstruction and movement','fold-local distance/NN/Mahalanobis/bounds and selected endpoint','actual frozen Q1 model replay','post-selection saved B model replay and training-scope check when available'], 'jobs_detail':results}
# 从指定结果目录运行复核并保存报告。
def main():
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--smoke-full-q1',action='store_true');a=ap.parse_args();report=run(a.root.resolve(),a.smoke_full_q1);out=Path(__file__).parent/(a.root.resolve().name+'_verification.json');out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='jobs_detail'},indent=2))
if __name__=='__main__':main()
