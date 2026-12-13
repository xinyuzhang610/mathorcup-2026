"""Independent CSS challenger, following Faletto & Bien equations 17--22.

No V4/V5 files are written. Sparse entity selection and weighted cluster
representatives are different estimands and never reported as interchangeable.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time,warnings
from pathlib import Path
import numpy as np,pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.stats import rankdata,norm
from sklearn.linear_model import Lasso,Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.ensemble import ExtraTreesRegressor
from joblib import Parallel,delayed
from sklearn.exceptions import ConvergenceWarning
import q2_optimize_v3 as source

ROOT=Path(__file__).parent;OUT=ROOT/'challengers_20261028/q2_cluster';SEED=281043907
TARGETS=['A_malt_all','A_hops_all','F_esters_all','acidity','bitternes','X4vg','dms','alcohol']
ALPHAS=[.015,.05,.15];B=20;R=20;Q=6

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# 按选择集合大小修正随机选择带来的稳定性。
def chance_stability(mask):
    z=np.asarray(mask,float);m,p=z.shape;k=z.sum(axis=1).mean();den=k/p*(1-k/p)
    return float(1-z.var(axis=0,ddof=1).mean()/den) if den>1e-12 and m>1 else None
def jaccard(mask):
    z=np.asarray(mask,dtype=float);inter=z@z.T;k=z.sum(axis=1);union=k[:,None]+k[None,:]-inter;ii=np.triu_indices(len(z),1);good=union[ii]>0
    return float((inter[ii][good]/union[ii][good]).mean()) if good.any() else None
def stats(mask):
    return dict(jaccard=jaccard(mask),nogueira=chance_stability(mask),mean_set_size=float(mask.sum(axis=1).mean()),empty_sets=int((mask.sum(axis=1)==0).sum()))

# 用训练数据的经验分布变换输入，并处理缺失值。
def normal_scores(a,b):
    """Train empirical normal scores, with bounded new extremes; missing != zero."""
    a=np.array(a,float);b=np.array(b,float);med=np.nanmedian(a,axis=0);med=np.where(np.isfinite(med),med,0)
    a=np.where(np.isfinite(a),a,med);b=np.where(np.isfinite(b),b,med);ta=np.empty_like(a);tb=np.empty_like(b)
    n=len(a);bound=.5/n
    for j in range(a.shape[1]):
        values,inverse,counts=np.unique(a[:,j],return_inverse=True,return_counts=True);ranks=(np.cumsum(counts)-.5*counts)/n
        ta[:,j]=norm.ppf(np.clip(ranks[inverse],bound,1-bound));tb[:,j]=norm.ppf(np.clip(np.interp(b[:,j],values,ranks),bound,1-bound))
    sd=ta.std(axis=0);sd=np.where(sd>1e-12,sd,1);mu=ta.mean(axis=0)
    return (ta-mu)/sd,(tb-mu)/sd

# 按正相关结构聚合特征，不使用目标标签。
def clusters(a):
    # Positive correlation clusters avoid cancellation in the original positive
    # representative weights. No target and no old module membership are used.
    z=rankdata(a,axis=0);z-=z.mean(axis=0);sd=np.sqrt((z*z).sum(axis=0));z/=np.where(sd>1e-12,sd,1)
    corr=np.clip(z.T@z,-1,1);dist=1-corr;np.fill_diagonal(dist,0)
    labels=fcluster(linkage(squareform((dist+dist.T)/2,checks=False),method='complete'),.3,criterion='distance')-1
    return labels

def fit_support(a,y,alpha):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model=Lasso(alpha=alpha,max_iter=4000,tol=1e-4).fit(a,y-y.mean())
    selected=np.argsort(-np.abs(model.coef_),kind='stable');selected=selected[np.abs(model.coef_[selected])>1e-10][:Q]
    return selected,len(caught),float(model.dual_gap_)

# 在训练数据内部交叉验证选择稀疏回归强度。
def alpha_train(x,y):
    errors=np.zeros(len(ALPHAS));count=0
    for tr,va in KFold(3,shuffle=True,random_state=SEED).split(x):
        a,b=normal_scores(x[tr],x[va]);mean=y[tr].mean()
        for k,alpha in enumerate(ALPHAS):
            model=Lasso(alpha=alpha,max_iter=4000,tol=1e-4).fit(a,y[tr]-mean);errors[k]+=np.mean((model.predict(b)+mean-y[va])**2)
        count+=1
    return ALPHAS[int(np.argmin(errors/count))]

# 构造大小相等的互补子样本，奇数时留出一行。
def complementary(n,seed):
    rng=np.random.default_rng(seed);perm=rng.permutation(n);h=n//2
    return perm[:h],perm[h:2*h] # odd n: one row is unused, both exactly floor(n/2)

# 重复互补抽样并累计特征及聚类被选中的次数。
def css(x,y,labels,alpha,seed):
    p=x.shape[1];nc=labels.max()+1;entity=np.zeros((2*B,p),bool);groups=np.zeros((2*B,nc),bool);members=np.zeros((2*B,len(x)),bool);warn=0;gap=0.
    for k in range(B):
        halves=complementary(len(x),seed+k)
        for h,sub in enumerate(halves):
            row=2*k+h;members[row,sub]=True;a,_=normal_scores(x[sub],x[sub]);sel,w,g=fit_support(a,y[sub],alpha);warn+=w;gap=max(gap,g);entity[row,sel]=True;groups[row,np.unique(labels[sel])]=True
    pi=entity.mean(axis=0);theta=groups.mean(axis=0);cl=np.lexsort((np.arange(nc),-theta))[:3]
    # Competition output adapter resolves ties by fixed source feature order.
    # Original sparse CSS shares weight among tied maxima; retain both outputs.
    sparse=[];weight=np.zeros((p,3));tieweight=np.zeros_like(weight);ties=[]
    for j,k in enumerate(cl):
        ids=np.flatnonzero(labels==k);best=ids[pi[ids]==pi[ids].max()];sparse.append(int(best[0]));ties.append(len(best));den=pi[ids].sum()
        if den>0:weight[ids,j]=pi[ids]/den
        else:weight[ids,j]=1/len(ids)
        tieweight[best,j]=1/len(best)
    direct=np.lexsort((np.arange(p),-pi))[:3]
    return dict(entity=entity,cluster=groups,half_membership=members,pi=pi,theta=theta,selected_clusters=cl,
        sparse=np.array(sparse),sparse_ties=np.array(ties),weighted=weight,sparse_original_weights=tieweight,direct=direct,
        convergence_warnings=warn,max_dual_gap=gap)

# 在指定外层训练范围内形成聚类和选择结果。
def outer_scope(scope,rows,x,y,targetids):
    labels=clusters(normal_scores(x[rows],x[rows])[0]);np.savez_compressed(OUT/f'clusters_scope{scope}.npz',labels=labels,scope_rows=rows)
    output=[]
    for ti in targetids:
        p=OUT/f'css_scope{scope}_target{ti}.npz'
        if p.exists():continue
        alpha=alpha_train(x[rows],y[rows,ti]);r=css(x[rows],y[rows,ti],labels,alpha,SEED+scope*10000+ti*100)
        np.savez_compressed(p,labels=labels,alpha=alpha,scope_rows=rows,**r)
        print('scope',scope,'target',ti,'clusters',int(labels.max()+1),'done',flush=True)

def perturb(rep,x,y,targetids):
    path=OUT/f'perturb_{rep:02}.npz'
    if path.exists():return
    rng=np.random.default_rng(SEED+900000+rep);rows=np.sort(rng.choice(len(x),int(.8*len(x)),replace=False));labels=clusters(normal_scores(x[rows],x[rows])[0]);output=[];direct=[];cluster_cover=[];warning=[]
    for ti in targetids:
        # Hyperparameters relearned on each perturbation training range, so this
        # measures the COMPLETE CSS output, not just variation among inner halves.
        alpha=alpha_train(x[rows],y[rows,ti]);r=css(x[rows],y[rows,ti],labels,alpha,SEED+1000000+rep*10000+ti*100)
        output.append(r['sparse']);direct.append(r['direct']);cluster_cover.append(np.isin(labels,r['selected_clusters']));warning.append(r['convergence_warnings'])
    np.savez_compressed(path,rows=rows,labels=labels,sparse=output,direct=direct,cluster_cover=cluster_cover,convergence_warnings=warning)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    xx,yy,styles,eligible,_,_=source._load();names=list(xx.columns);ci=np.array([names.index(c) for c in eligible]);chem=np.array([i for i,c in enumerate(names) if not c.startswith('style_')]);si=np.array([i for i,c in enumerate(names) if c.startswith('style_')]);x=xx.to_numpy(float);y=yy.to_numpy(float);tids=[list(yy.columns).index(t) for t in TARGETS];splits=np.load(ROOT/'artifacts/splits.npz')
    protocol={'status':'fixed_before_execution','seed':SEED,'targets':TARGETS,'target_selection':'fixed sensory families, not a ranking of prior winners','outer_folds':'original frozen three folds','input':'217 role=compound; empirical normal-score transform fitted locally, no original values overwritten',
        'CSS':'Faletto & Bien Eq17-22: individual base Lasso support -> cluster OR frequency; cluster reps formed AFTER individual supports, not PC1 selection',
        'clustering':'train-X only complete linkage on 1-positive Spearman, cut .30; all candidates retained, singleton allowed',
        'base':'Lasso alpha from [.015,.05,.15] train-only 3fold CV; at most6 nonzero, original source order tie; 20 exact equal-half complementary pairs; odd row omitted at random',
        'outputs':'3 clusters; weighted reps and original sparse tie-average; separate exact3 molecule adapter uses smallest source index among tied maxima, unsupported and ties reported',
        'stability':'20 fresh 80%-sample COMPLETE algorithm refits (including local clusters/alpha/CSS); entity217 vs cluster-member-cover217 separate; raw half selection separate; Nogueira unbiased Bernoulli variance adjustment; no false-discovery bound claim',
        'fidelity':'outer-test MSE/R2/style-incremental; 80tree ET same seed all sparse/SS3/weighted/tie-mean/complete217/complete231 variants, with/withoutstyle; weighted cluster representatives can use >3 chemicals',
        'MCR':'separate prespecified finite-model exploratory analysis only; no infinite-class population MCR bound',
        'references':['https://arxiv.org/abs/2201.00494','https://jmlr.org/papers/v18/17-514.html','https://jmlr.org/papers/v20/18-760.html'],
        'restrictions':'no V4/V5 modifications, no paper/PDF/figure/workbook/support package, all failures retained'}
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
    else:protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    codehash=sha(__file__);start=time.perf_counter()
    (OUT/'run_inputs.json').write_text(json.dumps({'script_sha256':codehash,'splits_sha256':sha(ROOT/'artifacts/splits.npz'),'data_sha256':sha(ROOT/'artifacts/model_data.npz') if (ROOT/'artifacts/model_data.npz').exists() else None,'protocol_sha256':sha(protocol_path)},indent=2),encoding='utf-8')
    scopes=[np.arange(len(x))]+[splits[f'train_{f}'] for f in range(3)]
    for scope,rows in enumerate(scopes):outer_scope(scope,rows,x[:,ci],y,tids)
    Parallel(n_jobs=2)(delayed(perturb)(rep,x[:,ci],y,tids) for rep in range(R))
    stability=[];outer=[];toprows=[];halfstats=[]
    for ti,t in zip(tids,TARGETS):
        for key in ('sparse','direct','cluster_cover'):
            masks=[]
            for rep in range(R):
                with np.load(OUT/f'perturb_{rep:02}.npz') as z:
                    if key=='cluster_cover':masks.append(z[key][TARGETS.index(t)])
                    else:
                        mask=np.zeros(217,bool);mask[z[key][TARGETS.index(t)]]=True;masks.append(mask)
            stability.append(dict(target=t,method=key,unit='cluster_member_cover' if key=='cluster_cover' else 'molecule',**stats(np.array(masks))))
        with np.load(OUT/f'css_scope0_target{ti}.npz') as z:
            for key in ('entity','cluster'):halfstats.append(dict(target=t,selection_level=key,unit='fixed_scope_cluster' if key=='cluster' else 'molecule',**stats(z[key])))
            for rank,j in enumerate(z['sparse'],1):toprows.append(dict(target=t,rank=rank,feature=eligible[j],individual_frequency=float(z['pi'][j]),cluster_frequency=float(z['theta'][z['labels'][j]]),ties_at_max=int(z['sparse_ties'][rank-1]),unsupported=bool(z['pi'][j]==0)))
        for f in range(3):
            train,test=splits[f'train_{f}'],splits[f'test_{f}'];ac,bc=normal_scores(x[train][:,chem],x[test][:,chem]);a=ac[:,[list(chem).index(i) for i in ci]];b=bc[:,[list(chem).index(i) for i in ci]]
            with np.load(OUT/f'css_scope{f+1}_target{ti}.npz') as z:
                designs={'css_sparse3':(a[:,z['sparse']],b[:,z['sparse']]),'SS_direct3':(a[:,z['direct']],b[:,z['direct']]),'css_weighted3clusters':(a@z['weighted'],b@z['weighted']),'css_original_sparse_ties':(a@z['sparse_original_weights'],b@z['sparse_original_weights']),'full217':(a,b),'full231':(ac,bc)}
                for method,(aa,bb) in designs.items():
                    for style in (False,True):
                        atr=np.c_[aa,x[train][:,si]] if style else aa;ate=np.c_[bb,x[test][:,si]] if style else bb
                        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,random_state=SEED+f*1000+ti,n_jobs=1).fit(atr,y[train,ti]);pred=model.predict(ate)
                        base=np.array([y[train[styles[train]==s],ti].mean() for s in styles[test]])
                        outer.extend(dict(target=t,fold=f,row=int(row),method=method,adjustment='plus_style' if style else 'chemical_only',observed=float(obs),predicted=float(p),style_baseline=float(bp)) for row,obs,p,bp in zip(test,y[test,ti],pred,base))
    pd.DataFrame(stability).to_csv(OUT/'complete_algorithm_stability.csv',index=False);pd.DataFrame(halfstats).to_csv(OUT/'base_half_stability.csv',index=False);pd.DataFrame(toprows).to_csv(OUT/'top3.csv',index=False);p=pd.DataFrame(outer);p.to_csv(OUT/'outer_predictions.csv',index=False)
    metrics=[]
    for (t,m,a),g in p.groupby(['target','method','adjustment']):
        mse=np.mean((g.observed-g.predicted)**2);bm=np.mean((g.observed-g.style_baseline)**2);metrics.append(dict(target=t,method=m,adjustment=a,mse=float(mse),r2=float(r2_score(g.observed,g.predicted)),incremental_skill=float(1-mse/bm)))
    met=pd.DataFrame(metrics);met.to_csv(OUT/'outer_metrics.csv',index=False)
    summary={'status':'computed_pending_verification','n_targets':len(tids),'n_complete_perturbations':R,'n_inner_pairs':B,'runtime_seconds':time.perf_counter()-start,'script_sha256':codehash,'stability':pd.DataFrame(stability).groupby('method')[['jaccard','nogueira','mean_set_size']].mean().to_dict(),'median_fidelity':{str(k):float(v) for k,v in met.groupby(['method','adjustment']).incremental_skill.median().items()},'limits':['8 scientifically prespecified targets, not all50','same beers/folds repeatedly studied; exploratory only','cluster cover and molecule stability are separate units','20 complete perturbations are not independent experiments or population CI']}
    assert sha(__file__)==codehash;(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
