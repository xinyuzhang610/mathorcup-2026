"""Distribution-level tolerance regions and tail-budget optimization."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from experiment import positions
from geometry import close_constraints, order_statistic
from v1src.data import PROJECT, csv_save, load_data


def rank_maps(y):
    # Model tails differentiably by piecewise-linear empirical quantiles.
    q=np.array([0.,.025,.15,.35,.55,.7,.8,.9,.95,.975,.99,1.])
    vals=np.quantile(y,q,axis=0).T
    # Extrapolate smoothly beyond the largest training value in rank space.
    outer=np.maximum(.13,vals[:,-1]-vals[:,-3])
    return q,vals,outer


def score_rank(y,mapping):
    q,vals,outer=mapping
    score=[]
    for j in range(y.shape[1]):
        at=np.searchsorted(vals[j],y[:,j],side='left').clip(0,len(q)-1)
        prev=np.maximum(at-1,0)
        width=vals[j,at]-vals[j,prev]
        frac=np.divide(y[:,j]-vals[j,prev],width,out=np.ones(len(y)),where=width>0)
        value=q[prev]+np.clip(frac,0,1)*(q[at]-q[prev])
        outside=y[:,j]>vals[j,-1]
        value[outside]=1.+(y[outside,j]-vals[j,-1])*.025/outer[j]
        score.append(value)
    return np.stack(score,axis=1).max(axis=1)


def rank_upper(t,mapping):
    q,vals,outer=mapping
    if t>1:
        return np.minimum(6.,vals[:,-1]+(t-1.)*outer/.025)
    return np.array([np.interp(t,q,z) for z in vals])


def tail_lp(y,shape,alpha=.10):
    """Joint convex tail allocation, fitted entirely to development outcomes."""
    n,d=y.shape
    I=np.arange(n*d)
    J=np.tile(np.arange(d),n)
    K=d+np.repeat(np.arange(n),d)
    A=coo_matrix((np.r_[-np.ones(n*d),-np.tile(shape,n)], (np.r_[I,I],np.r_[J,K])),
                 shape=(n*d,d+n)).tocsr()
    obj=np.r_[np.ones(d),np.full(n,shape.sum()/(n*alpha))]
    fit=linprog(obj,A_ub=A,b_ub=-y.ravel(),bounds=[(0,6)]*d+[(0,None)]*n,method='highs')
    if not fit.success:
        raise ValueError(f'tail allocation failed: {fit.message}')
    return fit.x[:d]


def find_upper(train,cal,kind):
    q0=np.quantile(train,.92,axis=0)
    q1=np.quantile(train,.99,axis=0)
    scale=.14+q1-q0
    if kind=='copula_rank':
        map=rank_maps(train)
        return rank_upper(order_statistic(score_rank(cal,map)),map)
    if kind=='tail_lp':
        a=tail_lp(train,scale)
    else:
        a=q0
    q=order_statistic(((cal-a)/scale).max(axis=1))
    return np.clip(a+q*scale,0,6)


def main():
    data=load_data()
    y=data.y.to_numpy()
    root=PROJECT/'results'
    folds=json.loads((root/'partitions.json').read_text('utf-8'))
    rows=[]
    artifact=[]
    for f in folds:
        groups=positions(data,f)
        outcomes=y[groups['dev']]
        cal=y[groups['calibration']]
        truth=y[groups['test']]
        for scenario in ('tail_scale','tail_lp','copula_rank'):
            u=find_upper(outcomes,cal,scenario)
            z=np.tile(u,(len(truth),1))
            lo,hi=close_constraints(np.zeros_like(z),z,data.rules)
            c=((truth>=lo-1e-9)&(truth<=hi+1e-9)).all(axis=1)
            rows.append(pd.DataFrame({'beer':data.x.index[groups['test']], 'repeat':f['repeat'],'fold':f['fold'],
                'technique':scenario,'coverage':c,'width':(hi-lo).mean(axis=1)}))
            artifact.append(hi[0])
    df=pd.concat(rows,ignore_index=True)
    csv_save(df,root/'population_tolerance_by_product.csv')
    ag=df.assign(experiment=np.where(df.repeat.lt(3),'matched','alternate')).groupby(['experiment','technique']).agg(
        coverage=('coverage','mean'),width=('width','mean')).reset_index()
    csv_save(ag,root/'population_tolerance.csv')
    np.savez_compressed(root/'population_endpoint_bounds.npz',upper=np.stack(artifact), attributes=data.y.columns.to_numpy(dtype=str))
    print(ag.to_string(index=False))


if __name__=='__main__':
    main()

