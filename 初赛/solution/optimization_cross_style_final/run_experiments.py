"""Cross-style experiment driver; smoke only unless explicit full execution."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed

SOL=Path(__file__).resolve().parents[1];sys.path.insert(0,str(SOL));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd,joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold,cross_val_score
import q3
from data import load_data,ARTIFACTS
import engine,methods

HERE=Path(__file__).resolve().parent
PAIRS=(('Pils/Lager','Tripel'),('Kriek','Tripel'),('Pils/Lager','Kriek'),('Lambic','Tripel'))
SEEDS=(20261028,20261029)
CACHE={}

def slug(x):return x.replace('/','_').replace(' ','_')
# 复用同一风格对和折的训练状态，并保存其来源校验值。
def one_job(job):
 pair,fold,source_idx,method,seed,root=job;key=(pair,fold)
 if key not in CACHE:
  ctx=engine.fold_context(load_data(),pair,fold);state_dir=Path(root)/'_fold_states'/f'{slug(pair[0])}_to_{slug(pair[1])}'/f'fold_{fold}';state_dir.mkdir(parents=True,exist_ok=True);state_path=state_dir/f'worker_{os.getpid()}.joblib';frozen_state={k:v for k,v in ctx.items() if k not in ('data','predictor')};joblib.dump(frozen_state,state_path,compress=3);ctx['_state_path']=str(state_path);ctx['_state_sha256']=hashlib.sha256(state_path.read_bytes()).hexdigest();CACHE[key]=ctx
 ctx=CACHE[key];beer=int(ctx['data']['beers'][source_idx]);output=Path(root)/f'{slug(pair[0])}_to_{slug(pair[1])}'/f'seed_{seed}'/f'fold_{fold}'/f'beer_{beer}'/method
 metadata=engine.evaluate(ctx,source_idx,method,seed,output);metadata['fold_state_path']=ctx['_state_path'];metadata['fold_state_sha256']=ctx['_state_sha256'];(output/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8');return {'directory':str(output),**metadata}

# 只为对应源风格的测试折样本建立实验任务。
def build_jobs(smoke,root):
 d=load_data();styles=d['styles'].astype(str);beers=d['beers'];splits=np.load(ARTIFACTS/'splits.npz');jobs=[]
 for pair in (PAIRS[:1] if smoke else PAIRS):
  for seed in ((SEEDS[0],) if smoke else SEEDS):
   for fold in range(3):
    for idx in splits[f'test_{fold}']:
     if styles[idx]!=pair[0] or (smoke and int(beers[idx]) not in [119,230]):continue
     for method in methods.METHODS:jobs.append((pair,fold,int(idx),method,seed,str(root)))
 return jobs

# 候选端点确定后，另用训练折模型开展探索性风格审计。
def posthoc_b(job_results,output):
 # Called only after every candidate search and endpoint selection has finished.
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');rows=[]
 for (source_style,target_style,fold),group in pd.DataFrame(job_results).groupby([lambda i:job_results[i]['pair'][0],lambda i:job_results[i]['pair'][1],lambda i:job_results[i]['fold']]):
  tr=splits[f'train_{fold}'];x,_=q3._fit_imputer(X[tr]);st=styles[tr];mask=np.isin(st,[source_style,target_style]);xx=x[mask];yy=(st[mask]==target_style).astype(int);counts=np.bincount(yy,minlength=2);nsplit=int(min(3,counts.min()));ntrain=len(xx)-int(np.ceil(len(xx)/nsplit));ncomp=min(10,ntrain-1,xx.shape[1]);model=make_pipeline(StandardScaler(),PCA(n_components=ncomp,svd_solver='full'),SVC(C=1,kernel='rbf'));cv=StratifiedKFold(n_splits=nsplit,shuffle=True,random_state=20261028+31*(fold+1));score=cross_val_score(model,xx,yy,cv=cv,scoring='balanced_accuracy',n_jobs=1);model.fit(xx,yy);target_scores=model.decision_function(x[st==target_style]);state_dir=output/'_style_b_states'/f'{slug(source_style)}_to_{slug(target_style)}'/f'fold_{fold}';state_dir.mkdir(parents=True,exist_ok=True);state_path=state_dir/'model_and_provenance.joblib';state={'model':model,'pair':[source_style,target_style],'fold':int(fold),'fold_train_indices':tr.tolist(),'fit_train_indices':tr[mask].tolist(),'target_training_scores':target_scores,'cv_balanced_scores':score,'cv_n_splits':nsplit,'cv_random_seed':20261028+31*(fold+1)};joblib.dump(state,state_path,compress=3);state_hash=hashlib.sha256(state_path.read_bytes()).hexdigest()
  for r in group.to_dict('records'):
   arr=np.load(Path(r['directory'])/'arrays.npz');src=arr['source_filled'];dst=arr['spectra'][int(r['best_candidate_id'])];b=model.decision_function(np.vstack([src,dst]));rows.append({'pair_source':source_style,'pair_target':target_style,'fold':int(fold),'seed':r['global_seed'],'beer':r['beer'],'method':r['method'],'best_candidate_id':r['best_candidate_id'],'fallback_source':r['fallback_source'],'style_b_source':float(b[0]),'style_b_after':float(b[1]),'style_b_gain':float(b[1]-b[0]),'style_b_same_direction':bool(not r['fallback_source'] and b[1]-b[0]>engine.TOL),'style_b_flip':bool(b[0]<0 and b[1]>=0),'target_train_score_percentile':float(np.mean(target_scores<=b[1])),'style_b_cv_balanced_mean':float(score.mean()),'style_b_cv_balanced_min':float(score.min()),'n_source_train':int(counts[0]),'n_target_train':int(counts[1]),'n_cv_splits':nsplit,'audit_scope':'post-selection exploratory B; family previously examined, not blind confirmation','b_state_path':str(state_path),'b_state_sha256':state_hash,'directory':r['directory']})
 pd.DataFrame(rows).to_csv(output/'style_B_audit.csv',index=False)

# 检查候选评分预算并记录任务完成状态。
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--execute-full',action='store_true');parser.add_argument('--smoke-a-only',action='store_true');parser.add_argument('--smoke-b-only',action='store_true');parser.add_argument('--smoke-v2',action='store_true');parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
 if args.smoke==args.execute_full:raise SystemExit('Choose exactly one of --smoke or --execute-full')
 if args.workers<1 or args.workers>3:raise SystemExit('worker limit is 1..3')
 if (args.smoke_a_only or args.smoke_b_only) and not args.smoke:raise SystemExit('selective smoke requires --smoke')
 if args.smoke_a_only and args.smoke_b_only:raise SystemExit('choose at most one selective smoke method')
 if args.smoke_v2 and (not args.smoke or args.smoke_a_only or args.smoke_b_only):raise SystemExit('smoke-v2 requires full six-job smoke')
 root=HERE/('smoke_v2' if args.smoke_v2 else ('smoke_sparse_A' if args.smoke_a_only else ('smoke_exact_B' if args.smoke_b_only else ('smoke' if args.smoke else 'results'))));root.mkdir(parents=True,exist_ok=True);jobs=build_jobs(args.smoke,root)
 if args.smoke_a_only:jobs=[j for j in jobs if j[3]=='A_sparse_copula']
 if args.smoke_b_only:jobs=[j for j in jobs if j[3]=='B_conditional_ot']
 expected_smoke=2 if args.smoke_a_only or args.smoke_b_only else 6
 if args.smoke and len(jobs)!=expected_smoke:raise RuntimeError(f'Expected {expected_smoke} smoke jobs, got {len(jobs)}')
 if not args.smoke and len(jobs)!=258:raise RuntimeError(f'Expected 258 source jobs, got {len(jobs)}')
 started=time.perf_counter();results=[]
 if args.workers==1:
  for job in jobs:results.append(one_job(job));print(json.dumps({'completed':len(results),'total':len(jobs),'beer':results[-1]['beer'],'method':results[-1]['method'],'seconds':results[-1]['elapsed_seconds']}),flush=True)
 else:
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
   futures=[pool.submit(one_job,job) for job in jobs]
   for future in as_completed(futures):results.append(future.result());print(json.dumps({'completed':len(results),'total':len(jobs),'beer':results[-1]['beer'],'method':results[-1]['method'],'seconds':results[-1]['elapsed_seconds']}),flush=True)
 if any(r['actual_q1_predict_rows']!=600 or r['n_candidates']!=600 for r in results):raise RuntimeError('candidate ledger violated')
 (root/'job_manifest.json').write_text(json.dumps({'status':'search_complete','seed_set':[SEEDS[0]] if args.smoke else list(SEEDS),'jobs':len(results),'q1_predict_rows':sum(r['actual_q1_predict_rows'] for r in results),'elapsed_seconds':time.perf_counter()-started,'jobs_detail':results},ensure_ascii=False,indent=2),encoding='utf8');posthoc_b(results,root);(root/'complete.json').write_text(json.dumps({'status':'complete','jobs':len(results),'q1_predict_rows':sum(r['actual_q1_predict_rows'] for r in results),'elapsed_seconds':time.perf_counter()-started},indent=2),encoding='utf8')
if __name__=='__main__':main()
