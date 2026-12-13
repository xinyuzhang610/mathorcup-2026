"""CV-defined finite-model reliance audit on prespecified sensory targets.

Inspired by Fisher, Rudin & Dominici (2019), not a population MCR confidence
bound or an optimization over all possible prediction models. Outer-test
responses never select the model class, candidates, or near-optimal members.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,time,itertools
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import joblib
import q2_cluster_mcr_challenger as css

ROOT=Path(__file__).parent;OUT=css.OUT/'rashomon';SEED=281049017
CONFIGS=['ridge10','ridge100','ET_leaf2','ET_leaf5','GB_depth1','GB_depth2']
EPS=[.01,.05,.10];PERMS=20

# 按配置构造不同回归模型及随机种子。
def construct(name,seed):
    if name.startswith('ridge'):return Ridge(alpha=float(name[5:]))
    if name.startswith('ET'):return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=int(name[-1]),max_features=.8,random_state=seed,n_jobs=1)
    return GradientBoostingRegressor(n_estimators=100,max_depth=int(name[-1]),learning_rate=.05,min_samples_leaf=4,random_state=seed)

# 生成单模型和两模型混合的权重配置。
def modelgrid():
    weights=np.eye(6).tolist();names=CONFIGS.copy()
    for i,j in itertools.combinations(range(6),2):
        for alpha in (.25,.50,.75):
            w=np.zeros(6);w[i]=alpha;w[j]=1-alpha;weights.append(w.tolist());names.append(f'{alpha:g}*{CONFIGS[i]}+{1-alpha:g}*{CONFIGS[j]}')
    return np.array(weights),names

# 按预定划分计算不同模型配置的对照结果。
def main():
    OUT.mkdir(parents=True,exist_ok=True);weights,class_names=modelgrid();xx,yy,styles,eligible,_,_=css.source._load();names=list(xx.columns);chem=np.array([i for i,c in enumerate(names) if not c.startswith('style_')]);ci=np.array([names.index(c) for c in eligible]);local=np.array([list(chem).index(i) for i in ci]);X=xx.to_numpy(float)[:,chem];Y=yy.to_numpy(float);targetids=[list(yy.columns).index(t) for t in css.TARGETS];splits=np.load(ROOT/'artifacts/splits.npz')
    protocol={'status':'fixed_before_execution','targets':css.TARGETS,'outer':'frozen original3fold','seed':SEED,'base_models':CONFIGS,'finite_class':'6 bases + .25/.5/.75 pairwise convex mixtures =51 fitted predictors per fold/target',
        'preprocess':'same local empirical normal scores as independentCSS; full231 chemistry, no style input; no raw measurement modifications',
        'near_optimal':'membership based ONLY on3fold CV within outertrain; MSE <= (1+epsilon)*best CV MSE; epsilon .05 main, .01/.10 locked sensitivity',
        'interpretation':'CV-defined finite near-optimal-class MR ranges, not in-sample original Rashomon set nor population/infinite-class MCR bound',
        'panel':'union outertrain CSS sparse3, outertrain Spearman3, and each base fulltrain top3 training scores among217 specific compounds; no test responses used',
        'reliance':'20 common random nonzero cyclic permutations, no self-switch; original outer-test switched MSE/original MSE, plus normalized loss difference; cluster member block switched jointly as extra dependence diagnostic, not conditional importance',
        'grouping':'outertrain CSS positive Spearman clusters; set size reported; chemical and block are different units',
        'endpoint':'no optimization/feature reselection using test reliance; no MCR score injected into outertest predictions',
        'references':['https://jmlr.org/papers/v20/18-760.html','https://pmc.ncbi.nlm.nih.gov/articles/PMC8323609/'],
        'limits':'candidate-class Monte Carlo reliance exploration; neither causality nor safety; negative MR delta permitted'}
    pp=OUT/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:pp.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    code_hash=css.sha(__file__);(OUT/'run_inputs.json').write_text(json.dumps({'code_sha256':code_hash,'helper_code_sha256':css.sha(css.__file__),'splits_sha256':css.sha(ROOT/'artifacts/splits.npz'),'protocol_sha256':css.sha(pp)},indent=2),encoding='utf-8');started=time.perf_counter()
    for f in range(3):
        tr,te=splits[f'train_{f}'],splits[f'test_{f}'];train,test=css.normal_scores(X[tr],X[te]);labels=np.load(css.OUT/f'clusters_scope{f+1}.npz')['labels'];n=len(te);rng=np.random.default_rng(SEED+f*1000);shifts=rng.integers(1,n,size=PERMS);perm=np.array([np.roll(np.arange(n),int(shift)) for shift in shifts]);np.savez_compressed(OUT/f'permutations_fold{f}.npz',test_rows=te,permutations=perm)
        for ti,target in zip(targetids,css.TARGETS):
            path=OUT/f'fold{f}_target{ti}.npz'
            if path.exists():continue
            inner=np.zeros((len(tr),6));inner_membership=[]
            for k,(a,b) in enumerate(KFold(3,shuffle=True,random_state=SEED+f).split(tr)):
                aa,bb=css.normal_scores(X[tr[a]],X[tr[b]])
                for j,name in enumerate(CONFIGS):inner[b,j]=construct(name,SEED+f*10000+ti*100+j).fit(aa,Y[tr[a],ti]).predict(bb)
                inner_membership.append({'train':tr[a].tolist(),'validation':tr[b].tolist()})
            all_inner=inner@weights.T;loss=np.mean((all_inner-Y[tr,ti,None])**2,axis=0);members=np.array([loss<=(1+e)*loss.min()+1e-12 for e in EPS]);bases=[];panel=set()
            with np.load(css.OUT/f'css_scope{f+1}_target{ti}.npz') as z:panel.update(z['sparse'].tolist())
            rankcor=np.nan_to_num([abs(spearmanr(X[tr,local[j]],Y[tr,ti],nan_policy='omit').statistic) for j in range(217)]);panel.update(np.argsort(-rankcor,kind='stable')[:3].tolist())
            for j,name in enumerate(CONFIGS):
                model=construct(name,SEED+f*10000+ti*100+j).fit(train,Y[tr,ti]);bases.append(model)
                scores=np.abs(model.coef_) if hasattr(model,'coef_') else model.feature_importances_
                panel.update(np.argsort(-scores[local],kind='stable')[:3].tolist())
            # Membership is frozen here before accessing outer-test losses.
            panel=np.array(sorted(panel),int);base_pred=np.stack([m.predict(test) for m in bases],axis=1);pred=base_pred@weights.T;normal_loss=np.mean((pred-Y[te,ti,None])**2,axis=0);ratios=[];diffs=[];blockratios=[];blockdiffs=[]
            for kind in ('molecule','block'):
                vals=[];deltas=[]
                for c in panel:
                    change=np.array([local[c]]) if kind=='molecule' else local[np.where(labels==labels[c])[0]]
                    tests=np.repeat(test[None,:,:],PERMS,axis=0)
                    for r in range(PERMS):tests[r][:,change]=test[perm[r]][:,change]
                    flat=tests.reshape(-1,test.shape[1]);sw=np.stack([m.predict(flat) for m in bases],axis=1)@weights.T;sw=sw.reshape(PERMS,n,len(weights));swloss=((sw-Y[te,ti][None,:,None])**2).mean(axis=(0,1));vals.append(swloss/np.maximum(normal_loss,1e-12));deltas.append(swloss-normal_loss)
                if kind=='molecule':ratios=np.array(vals);diffs=np.array(deltas)
                else:blockratios=np.array(vals);blockdiffs=np.array(deltas)
            np.savez_compressed(path,train_rows=tr,test_rows=te,inner_predictions=inner,cv_losses=loss,members=members,weights=weights,panel=panel,labels=labels,original_loss=normal_loss,predictions=pred,ratio=ratios,delta_mse=diffs,block_ratio=blockratios,block_delta_mse=blockdiffs,permutations=perm)
            (OUT/f'fold{f}_target{ti}_train_splits.json').write_text(json.dumps(inner_membership),encoding='utf-8');joblib.dump(bases,OUT/f'fold{f}_target{ti}_bases.joblib',compress=3)
            print('MCR fold',f,target,'panel',len(panel),'main class size',int(members[1].sum()),flush=True)
    ranges=[];memberships=[];predictions=[];rankagreement=[]
    for f in range(3):
        for ti,target in zip(targetids,css.TARGETS):
            with np.load(OUT/f'fold{f}_target{ti}.npz') as z:
                for ei,e in enumerate(EPS):
                    member=z['members'][ei];nclass=int(member.sum())
                    for j,c in enumerate(z['panel']):
                        for kind,key,deltakey in [('molecule','ratio','delta_mse'),('cluster_block','block_ratio','block_delta_mse')]:
                            r=z[key][j,member];delta=z[deltakey][j,member];ranges.append(dict(fold=f,target=target,epsilon=e,feature=eligible[c],unit=kind,group_size=1 if kind=='molecule' else int((z['labels']==z['labels'][c]).sum()),n_models=nclass,mr_min=float(r.min()),mr_max=float(r.max()),mr_median=float(np.median(r)),delta_mse_min=float(delta.min()),delta_mse_max=float(delta.max()),all_positive=bool((delta>0).all()),all_nonpositive=bool((delta<=0).all()),mixed_sign=bool(delta.min()<=0<delta.max())))
                    if nclass>1:
                        s=z['ratio'][:,member];order=np.argsort(-s,axis=0,kind='stable')[:3];sets=[set(order[:,k]) for k in range(nclass)];js=[len(a&b)/len(a|b) for k,a in enumerate(sets) for b in sets[k+1:]];rankagreement.append(dict(fold=f,target=target,epsilon=e,n_models=nclass,mean_top3_pairwise_jaccard=float(np.mean(js)),unit='within_training_selected_panel_heldout_reliance_rank'))
                    for j,name in enumerate(class_names):memberships.append(dict(fold=f,target=target,epsilon=e,model=name,cv_mse=float(z['cv_losses'][j]),included=bool(member[j]),test_mse=float(z['original_loss'][j])))
                for j,name in enumerate(class_names):predictions.extend(dict(fold=f,target=target,model=name,row=int(row),observed=float(Y[row,ti]),predicted=float(p)) for row,p in zip(z['test_rows'],z['predictions'][:,j]))
    pd.DataFrame(ranges).to_csv(OUT/'reliance_ranges.csv',index=False);pd.DataFrame(memberships).to_csv(OUT/'model_membership.csv',index=False);pd.DataFrame(predictions).to_csv(OUT/'outer_predictions.csv',index=False);pd.DataFrame(rankagreement).to_csv(OUT/'attribution_agreement.csv',index=False)
    rr=pd.DataFrame(ranges);mainrows=rr[(rr.epsilon==.05)&rr.unit.eq('molecule')];summary={'status':'computed_pending_verification','runtime_seconds':time.perf_counter()-started,'code_sha256':code_hash,'finite_class_size':len(weights),'n_targets':8,'n_outer_folds':3,'main_target_fold_nmodels':pd.DataFrame(memberships).query('epsilon==.05').groupby(['target','fold']).included.sum().to_dict().__str__(),'main_molecule_rows':len(mainrows),'main_mixed_sign_rows':int(mainrows.mixed_sign.sum()),'main_all_positive_rows':int(mainrows.all_positive.sum()),'main_all_nonpositive_rows':int(mainrows.all_nonpositive.sum()),'limits':protocol['interpretation']}
    assert css.sha(__file__)==code_hash;(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
