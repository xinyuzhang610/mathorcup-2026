"""Exploratory rank screening controls; no final-paper artifacts are written.

Same scope/draws as q2_optimize_v4. The marginal and style-residual
estimands are explicitly separate. Selection never uses outer-test targets.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from joblib import Parallel,delayed
import q2_optimize_v3 as v3
import q2_optimize_v4 as v4

OUT=Path(__file__).parent/'optimization_v4/q2/rank_screen'
RULES=('marginal_spearman','marginal_redundancy025','style_residual_spearman','style_residual_redundancy025')

def standardized(a):
    z=a-a.mean(axis=0); d=np.sqrt((z*z).sum(axis=0))
    return z/np.where(d>1e-12,d,1)

# 在每种风格内去均值，构造条件关联分析输入。
def residual(a,s):
    out=a.copy()
    for label in np.unique(s):
        ii=np.flatnonzero(s==label);out[ii]-=out[ii].mean(axis=0)
    return out

# 按重采样数据计算秩关联，选择兼顾相关性与冗余的候选。
def select_one(draw,x,y,s):
    a=pd.DataFrame(x[draw]).fillna(pd.DataFrame(x[draw]).median()).fillna(0).to_numpy()
    rx=standardized(rankdata(a,axis=0)); ry=standardized(rankdata(y[draw],axis=0))
    choices=[]; scorearr=[]
    for conditional in (False,True):
        u=standardized(residual(rx,s[draw])) if conditional else rx
        v=standardized(residual(ry,s[draw])) if conditional else ry
        relevance=np.square(u.T@v); redundancy=np.square(u.T@u)
        for penalty in (0,.25):
            picks=np.zeros((y.shape[1],3),int)
            for t in range(y.shape[1]):
                chosen=[]
                for _ in range(3):
                    score=relevance[:,t].copy()
                    if chosen:score-=penalty*redundancy[:,chosen].mean(axis=1)
                    score[chosen]=-np.inf
                    chosen.append(int(np.argmax(score)))
                picks[t]=chosen
            choices.append(picks);scorearr.append(relevance.T)
    return np.array(choices),np.array(scorearr)

# 比较不同重采样所得候选集合的重合度。
def jaccard(top):
    # top shape replicate,target,3; all sets have exactly three distinct entries.
    z=np.zeros((top.shape[0],top.shape[1],217),np.int8)
    np.put_along_axis(z,top,1,axis=2)
    out=[]
    for t in range(top.shape[1]):
        inter=z[:,t,:].astype(float)@z[:,t,:].T
        ii=np.triu_indices(len(top),1);out.append(float((inter/(6-inter))[ii].mean()))
    return np.array(out)

# 仅用训练折拟合并在测试折评价选出的候选。
def refit(f,ti,choices,x,y,s,cidx,train,test):
    outputs=[]; style=np.array([i for i in range(x.shape[1]) if i not in set(cidx)])
    # cidx here covers all 231 chemical columns; style covers only dummy columns.
    mean=y[train,ti].mean(); baseline=np.array([y[train[s[train]==s[i]],ti].mean() for i in test])
    for r,rule in enumerate(RULES):
        for adjust in (False,True):
            cols=choices[r,ti]
            if adjust:cols=np.r_[cols,style]
            aa=pd.DataFrame(x[train][:,cols]);med=aa.median().fillna(0)
            a=aa.fillna(med).to_numpy();b=pd.DataFrame(x[test][:,cols]).fillna(med).to_numpy()
            # Match existing V4 rule-specific forest seeds for a fair refit control.
            model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,
                random_state=v4.BASE_SEED+50000000+f*100000+ti*10,n_jobs=1)
            pred=model.fit(a,y[train,ti]).predict(b)
            outputs.extend(dict(fold=f,target_index=ti,row=int(i),method=rule,
                adjustment='plus_style' if adjust else 'chemical_only',observed=float(obs),predicted=float(p),
                style_baseline=float(base),global_baseline=float(mean))
                for i,obs,p,base in zip(test,y[test,ti],pred,baseline))
    return outputs

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={'status':'protocol_before_computation','rules':list(RULES),'redundancy_penalty':.25,
        'relevance':'squared Spearman correlation; conditional mode de-means ranked X and y within training style',
        'redundancy':'mean squared training Spearman correlation with already selected chemicals',
        'scopes':'full60+original3fold20 each; exact draws from V4 BASE_SEED',
        'prediction':'80-tree ET, frozen min_leaf2/max_features.8; same seeds across rules; 3 actual chemicals with/without style',
        'interpretation':'exploratory association, neither causal attribution nor strict conditional relevance',
        'comparison':'same-scope entity J; old V4 forest predictions for context; no exterior evaluation used to choose features'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    started=time.perf_counter();xx,yy,s,eligible,meta,modules=v3._load();x=xx.to_numpy(float);y=yy.to_numpy(float)
    ids=np.array([xx.columns.get_loc(c) for c in eligible]);chem=np.array([i for i,c in enumerate(xx.columns) if not c.startswith('style_')])
    splits=np.load(Path(__file__).parent/'artifacts/splits.npz');stabilities=[];choices_all={};frequency=[]
    for scope in range(4):
        rows=np.arange(len(x)) if scope==0 else splits[f'train_{scope-1}'];n=60 if scope==0 else 20
        results=[]
        for rep in range(n):
            draw,_=v4.draw_for(s[rows],scope,rep);results.append(select_one(draw,x[rows][:,ids],y[rows],s[rows]))
        tops=np.stack([r[0] for r in results]);relevances=np.stack([r[1] for r in results])
        choices=np.zeros((4,y.shape[1],3),int)
        for mi,method in enumerate(RULES):
            freq=np.array([(tops[:,mi]==j).any(axis=-1).mean(axis=0) for j in range(len(ids))]).T
            for ti,t in enumerate(yy.columns):
                order=np.lexsort((np.arange(len(ids)),-relevances[:,mi,ti].mean(axis=0),-freq[ti]))[:3]
                choices[mi,ti]=ids[order]
                if scope==0:
                    for rank,j in enumerate(order,1):frequency.append(dict(target=t,method=method,rank=rank,feature=eligible[j],selection_frequency=float(freq[ti,j])))
            if scope==0:
                js=jaccard(tops[:,mi]);stabilities.extend(dict(method=method,target=t,jaccard=float(val)) for t,val in zip(yy.columns,js))
        np.savez_compressed(OUT/f'bootstrap_scope_{scope}.npz',scope_rows=rows,top3=tops,choices=choices,relevance=relevances)
        choices_all[scope]=choices
        print('selected scope',scope,flush=True)
    pd.DataFrame(stabilities).to_csv(OUT/'stability.csv',index=False);pd.DataFrame(frequency).to_csv(OUT/'full_top3.csv',index=False)
    outer=[]
    for fold in range(3):
        train,test=splits[f'train_{fold}'],splits[f'test_{fold}']
        pieces=Parallel(n_jobs=2)(delayed(refit)(fold,t,choices_all[fold+1],x,y,s,chem,train,test) for t in range(y.shape[1]))
        for p in pieces:outer.extend(p)
        print('predicted fold',fold,flush=True)
    frame=pd.DataFrame(outer);frame['target']=frame.target_index.map(dict(enumerate(yy.columns)));frame.to_csv(OUT/'outer_predictions.csv',index=False)
    metrics=[]
    for (method,adj,t),g in frame.groupby(['method','adjustment','target']):
        mse=np.mean((g.predicted-g.observed)**2);sb=np.mean((g.style_baseline-g.observed)**2)
        metrics.append(dict(method=method,adjustment=adj,target=t,r2=float(r2_score(g.observed,g.predicted)),mse=float(mse),incremental_skill=float(1-mse/sb)))
    mf=pd.DataFrame(metrics);mf.to_csv(OUT/'outer_metrics.csv',index=False)
    stats=[]
    for (m,a),g in mf.groupby(['method','adjustment']):
        stats.append(dict(method=m,adjustment=a,mean_jaccard=float(pd.DataFrame(stabilities).query('method==@m').jaccard.mean()),
            median_r2=float(g.r2.median()),median_incremental_skill=float(g.incremental_skill.median()),positive_skill_targets=int((g.incremental_skill>0).sum())))
    summary={'status':'computed_pending_independent_verification','runtime_seconds':time.perf_counter()-started,'results':stats,
        'caveats':['three folds reused after seeing earlier methods; exploratory, not confirmatory','fixed three associations do not explain all flavor synergy','rank tie handling uses average ranks, final tie break source order','module scores not computed; cannot compare entity J to module J']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
