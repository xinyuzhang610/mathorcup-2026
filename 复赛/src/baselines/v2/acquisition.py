"""Budgeted measurement design on the very same held-out products."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from v1src.data import PROJECT, csv_save, load_data, rule_project
from v1src.models import make_masks
from experiment import product_arrays, positions
from v2models import clean_prob, fit_routes


BUDGETS=(34,68,112)


def greedy_order(vectors):
    """Greedy log-det; score updates follow the matrix determinant lemma."""
    metric=np.eye(vectors.shape[1])
    remaining=np.ones(len(vectors),dtype=bool)
    selected=[]
    gains=[]
    for _ in range(len(vectors)):
        V=vectors@metric
        increment=np.einsum('ij,ij->i',V,vectors)
        k=int(np.flatnonzero(remaining)[increment[remaining].argmax()])
        selected.append(k)
        gains.append(np.log1p(max(increment[k],0.)))
        metric-=np.outer(V[k],V[k])/(1.+max(increment[k],0.))
        remaining[k]=False
    return np.asarray(selected),np.asarray(gains)


def observed_only(x,orders,budget):
    a=np.full_like(x,np.nan)
    for i,order in enumerate(orders):
        elig=order[np.isfinite(x[i,order])][:budget]
        a[i,elig]=x[i,elig]
    return a


def info_all(vectors,x):
    eye=np.eye(vectors.shape[1])
    result=[]
    for mask in np.isfinite(x):
        sub=vectors[mask]
        result.append(float(np.linalg.slogdet(eye+sub.T@sub)[1]/2.))
    return result


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alternate',action='store_true')
    config=parser.parse_args()
    prefix='measurement_alt_' if config.alternate else 'measurement_'
    data=load_data()
    X,S,Y,V,orig=product_arrays(data)
    root=PROJECT/'results'
    parts=json.loads((root/'partitions.json').read_text('utf-8'))
    results,panels=[],[]
    for f in (parts[9:] if config.alternate else parts[:9]):
        clock=perf_counter()
        fold=positions(data,f)
        i,t=fold['dev'],fold['test']
        seed=f['seed']
        rng=np.random.default_rng(seed+215)
        masks=make_masks(X[i],orig,'mcar',seed+500)
        fit=fit_routes(X[i],S[i],Y[i],V[i],len(data.class_names),masks,['kernel','gaussian'])
        chem=fit['kernel'].chemistry
        bayes=fit['gaussian'].style
        latent=chem.factor/np.sqrt(chem.noise[:,None])
        # A second geometry local to style discriminants, with shrinkage.
        c=bayes.centers.T
        c=c-c.mean(axis=1,keepdims=True)
        contrast=c/np.sqrt(chem.noise[:,None])
        trace_latent=np.sum(latent**2).clip(.01,None)
        trace_contrast=np.sum(contrast**2).clip(.01,None)
        hybrid=np.column_stack([latent,contrast*np.sqrt(1.2*trace_latent/trace_contrast)])
        opt,gain=greedy_order(latent)
        hyb,h_gain=greedy_order(hybrid)
        methods={'d_optimal':np.broadcast_to(opt,(len(t),len(opt))),
                 'hybrid_d_optimal':np.broadcast_to(hyb,(len(t),len(hyb))),
                 'univariate_style':np.broadcast_to(np.argsort(-(contrast**2).sum(axis=1)),(len(t),len(hyb)))}
        for name,arr,seq in [('d_optimal',opt,gain),('hybrid_d_optimal',hyb,h_gain)]:
            panels.extend({'repeat':f['repeat'],'fold':f['fold'],'plan':name,'rank':j+1,'field':data.x.columns[k],
                           'logdet_increment':seq[j],'source_group':orig[k]} for j,k in enumerate(arr))
        # Two equally sized random comparator panels per test product.
        for k in range(2):
            methods['random_'+str(k)]=rng.random((len(t),X.shape[1])).argsort(axis=1)
        for budget in BUDGETS:
            for name,order in methods.items():
                x=observed_only(X[t],order,budget)
                cloud=chem.posterior(x)
                ps,ys,pr=fit['kernel'].predict(x,cloud)
                ps=clean_prob(.60*ps+.40*bayes.predict(x))
                yi=rule_project(ys,data.rules)
                p=ps[np.arange(len(ps)),S[t]]
                df=pd.DataFrame({'repeat':f['repeat'],'fold':f['fold'],'beer':data.x.index[t],'budget':budget,'plan':name,
                            'visible':np.isfinite(x).sum(axis=1),'factor_information':info_all(latent,x),
                            'combined_information':info_all(hybrid,x),
                            'style':S[t],'guess':ps.argmax(axis=1),'truth_style_probability':p,
                            'mae':np.abs(yi-Y[t]).mean(axis=1),'risk':pr[:,1], 'event':V[t]>1.})
                results.append(df)
        print(f"acquisition r{f['repeat']}f{f['fold']} {perf_counter()-clock:.1f}s",flush=True)
    full=pd.concat(results,ignore_index=True)
    assert full.visible.eq(full.budget).all()
    csv_save(full,root/(prefix+'budget_products.csv'))
    csv_save(pd.DataFrame(panels),root/(prefix+'panels.csv'))
    full['group']=full['plan'].str.replace(r'random_\d','random',regex=True)
    stats=[]
    for (budget,name),d in full.groupby(['budget','group']):
        stats.append({'budget':budget,'plan':name,'beers':d.beer.nunique(),
                      'style_macro_f1':f1_score(d['style'],d.guess,average='macro',zero_division=0),
                      'mae':d.mae.mean(),'brier':np.mean((d['risk']-d.event)**2),
                      'factor_information':d['factor_information'].mean(),
                      'combined_information':d['combined_information'].mean()})
    csv_save(pd.DataFrame(stats),root/(prefix+'budget_metrics.csv'))
    print(pd.DataFrame(stats).round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()

