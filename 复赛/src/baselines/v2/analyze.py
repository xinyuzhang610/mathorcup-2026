"""Frozen V1 comparisons and beer-level paired uncertainty summaries."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, balanced_accuracy_score

from v1src.data import PROJECT, RISK_THRESHOLDS, csv_save, json_save


ROOT=PROJECT/'results'
REF=PROJECT/'reference_v1/results'
SOURCES=(ROOT/'folds',PROJECT/'results_second/folds')
KEY=['repeat','fold','mechanism','rate','beer']
TARGETS=('mae','brier','width','coverage','macro_f1')


def load_new():
    by_fold={}
    for folder in SOURCES:
        for file in folder.glob('r*_f*.csv'):
            if '_selection' not in file.name:
                if file.stem in by_fold:
                    raise ValueError(f'overlapping fold {file.stem}')
                by_fold[file.stem]=file
    frames=[pd.read_csv(p) for p in sorted(by_fold.values())]
    return pd.concat(frames,ignore_index=True),[
        path.with_suffix('.npz') for path in sorted(by_fold.values())
    ]


def old_frozen():
    with np.load(REF/'q2_predictions.npz',allow_pickle=False) as f:
        truth=f['sensory_truth']
        point=f['sensory_prediction']
        risk=f['proxy_calibrated'][:,1]
        lo,hi=f['joint_lo'],f['joint_hi']
        joint=((truth>=lo-1e-6)&(truth<=hi+1e-6)).all(axis=1)
        result=pd.DataFrame({**{k:f[k] for k in KEY},'route':'v1_frozen',
            'style':f['style_index'],'guess':f['style_probability'].argmax(axis=1),
            'macro_component':-np.log(f['style_probability'][np.arange(len(risk)),f['style_index']].clip(1e-8,1)),
            'risk':risk,'event':f['proxy_severity']>1.0,'mae':np.abs(truth-point).mean(axis=1),
            'coverage':joint,'width':(hi-lo).mean(axis=1)})
    ext=pd.read_csv(REF/'extensions_by_product.csv').query("method=='mask_weighted_graph_tree'").rename(
        columns={'true_style':'style','style_guess':'guess','classification_nll':'macro_component',
                 'proxy_probability':'risk','proxy_true':'event','sensory_absolute_error':'mae',
                 'joint_coverage_blend':'coverage'})
    ext['route']='v1_exploratory'
    ext=ext[KEY+['route','style','guess','macro_component','risk','event','mae','coverage']]
    return pd.concat([result,ext],ignore_index=True)


def scalar_metrics(beer):
    cols=beer.dropna(subset=['event','risk'])
    y=cols['event'].to_numpy(float)
    p=cols['risk'].to_numpy(float).clip(1e-8,1-1e-8)
    pred=beer.dropna(subset=['style','guess'])
    out={'rows':len(beer),'beers':beer.beer.nunique()}
    if len(cols):
        out.update(brier=np.mean((p-y)**2),ap=average_precision_score(y,p),
                   logloss=np.mean(-y*np.log(p)-(1-y)*np.log(1-p)))
    if len(pred):
        out.update(macro_f1=f1_score(pred['style'],pred.guess,average='macro',zero_division=0),
                   accuracy=np.mean(pred['style']==pred.guess),
                   balanced_recall=balanced_accuracy_score(pred['style'],pred.guess),
                   macro_nll=pred.groupby('style').macro_component.mean().mean())
    for name in ('mae','width','coverage','marginal','region_coverage'):
        if name in beer and beer[name].notna().any():
            out[name]=beer[name].astype(float).mean()
    return out


def aggregate(df,keys=('mechanism','rate','route')):
    rows=[]
    for key, part in df.groupby(list(keys)):
        rows.append(dict(zip(keys,key,strict=True),**scalar_metrics(part)))
    return pd.DataFrame(rows)


def f1_bootstrap(a,b,rng,draws=1600):
    a=a[['beer','style','guess']].dropna()
    b=b[['beer','style','guess']].dropna()
    beers=sorted(set(a['beer']).intersection(b['beer']))
    v={name:i for i,name in enumerate(beers)}
    count = max(a['style'].max(),b['style'].max(),a.guess.max(),b.guess.max())
    c=int(count)+1
    true=a.groupby('beer')['style'].first().loc[beers].to_numpy(int)
    matrices=[]
    for d in (a,b):
        data=d[d.beer.isin(beers)]
        M=np.zeros((len(beers),c,c),dtype='float32')
        np.add.at(M,(data.beer.map(v),data['style'].astype(int),data.guess.astype(int)),1)
        matrices.append(M)
    sampling=np.zeros((draws,len(beers)),dtype='float32')
    for k in np.unique(true):
        ids=np.flatnonzero(true==k)
        random=rng.choice(ids,(draws,len(ids)),replace=True)
        np.add.at(sampling,(np.arange(draws)[:,None],random),1)
    metrics=[]
    for m in matrices:
        counts=(sampling@m.reshape(len(beers),-1)).reshape(draws,c,c)
        support=counts.sum(axis=1)+counts.sum(axis=2)
        f=np.divide(2*np.diagonal(counts,axis1=1,axis2=2),support,out=np.zeros_like(support),where=support>0)
        metrics.append(f.mean(axis=1))
    return np.quantile(metrics[0]-metrics[1],[.025,.975])


def paired(all,stats):
    rng=np.random.default_rng(9412)
    comparisons=[
        ('v2_selected','v1_frozen'),('v2_selected','v1_exploratory'),('pool','v1_frozen'),
        ('kernel','mean_kernel'),('kernel','flat_kernel'),('gaussian','kernel'),('overlap','gaussian'),
        ('interval_card','v1_frozen'),('interval_card','interval_symmetric'),
        ('interval_gap_card','interval_card'),('risk_residual_shrink','risk_prior'),
        ('risk_residual_shrink','v1_exploratory')]
    all=all.assign(brier=(all['risk']-all['event'].astype(float))**2)
    rows=[]
    for (mechanism,rate), part in all.groupby(['mechanism','rate']):
        for A,B in comparisons:
            a=part[part.route==A]; b=part[part.route==B]
            if a.empty or b.empty:
                continue
            sa=stats[(stats.mechanism==mechanism)&(stats.rate==rate)&(stats.route==A)].iloc[0]
            sb=stats[(stats.mechanism==mechanism)&(stats.rate==rate)&(stats.route==B)].iloc[0]
            for m in TARGETS:
                if not np.isfinite(sa[m]) or not np.isfinite(sb[m]):
                    continue
                if m=='macro_f1':
                    lo,hi=f1_bootstrap(a,b,rng)
                else:
                    means=a.groupby('beer')[m].mean().sub(b.groupby('beer')[m].mean()).dropna()
                    sim=rng.choice(means.to_numpy(),(1600,len(means)),replace=True).mean(axis=1)
                    lo,hi=np.quantile(sim,[.025,.975])
                rows.append({'mechanism':mechanism,'rate':rate,'candidate':A,'reference':B,
                             'metric':m,'delta':sa[m]-sb[m],'lo95':lo,'hi95':hi})
    return pd.DataFrame(rows)


def strat_results(newer):
    selected=newer[(newer.route.eq('v2_selected')) & (newer.repeat.lt(3))].copy()
    selected['correct']=selected['style']==selected['guess']
    sub=selected[selected.mechanism.eq('mcar')]
    by_style=(sub.groupby(['rate','style'])
        .agg(beer_n=('beer','nunique'),recall=('correct','mean'),mae=('mae','mean')).reset_index())
    names=json.loads((ROOT/'schema.json').read_text('utf-8'))['style']
    by_style['style_name']=by_style['style'].astype(int).map(dict(enumerate(names)))
    csv_save(by_style,ROOT/'failure_by_style.csv')
    return by_style


def risk_stability(newer, npz_paths):
    table=pd.read_csv(ROOT/'q1_panel_proxy_stability.csv')
    lines=[]
    for path in npz_paths:
        with np.load(path,allow_pickle=False) as f:
            for j,th in enumerate(RISK_THRESHOLDS):
                lines.append(pd.DataFrame({'beer':f['beer'],'repeat':f['repeat'],'fold':f['fold'],'mechanism':f['mechanism'],
                    'rate':f['rate'],'threshold':th,'risk':f['risk'][:,j],
                    'risk_residual_shrink':f['risk_residual_shrink'][:,j],'event':f['severity']>th}))
    predictions=pd.concat(lines,ignore_index=True)
    csv_save(predictions,ROOT/'risk_threshold_predictions.csv')
    grouped=predictions[predictions.repeat.lt(3)].groupby(['mechanism','rate','threshold'])
    rows=[]
    for (m,r,t),g in grouped:
        truth=g.event.to_numpy(float)
        rows.append({'mechanism':m,'rate':r,'threshold':t,'positive_beers':g.loc[g.event,'beer'].nunique(),
                     'brier':np.mean((g.risk-truth)**2),'ap':average_precision_score(truth,g.risk),
                     'shrunk_brier':np.mean((g.risk_residual_shrink-truth)**2)})
    csv_save(pd.DataFrame(rows),ROOT/'risk_threshold_sensitivity.csv')
    pred=newer[newer.repeat.lt(3)&newer.route.eq('v2_selected')&newer.mechanism.eq('mcar')]
    joined=pred.merge(table,on='beer',validate='many_to_one')
    joined['fold_brier']=(joined.risk-joined.event.astype(float))**2
    joined['instability_band']=pd.cut(joined.bootstrap_flip_probability,[-1,.1,.2,.35,1],include_lowest=True).astype(str)
    c=(joined.groupby(['rate','instability_band']).agg(beers=('beer','nunique'),
            error=('fold_brier','mean'),event_rate=('event','mean')).reset_index())
    csv_save(c,ROOT/'risk_instability_by_error.csv')


def main():
    new,npzs=load_new()
    if len(npzs)!=12:
        raise ValueError(f'expecting 12 folds, got {len(npzs)}')
    old=old_frozen()
    val=pd.concat([new[new.repeat.lt(3)],old],ignore_index=True)
    possible=val[val.route.eq('v2_selected')].merge(old[old.route.eq('v1_frozen')],on=KEY,validate='one_to_one')
    if len(possible)!=7500 or not np.all(possible.style_x==possible.style_y) or not np.all(possible.event_x==possible.event_y):
        raise ValueError('paired labels or product identities differ')
    summary=aggregate(val)
    csv_save(summary,ROOT/'paired_metrics.csv')
    csv_save(paired(val,summary),ROOT/'paired_differences.csv')
    csv_save(aggregate(new[new.repeat.eq(3)]),ROOT/'alternate_partition_metrics.csv')
    csv_save(aggregate(new[new.repeat.lt(3)],('mechanism','rate','route','repeat')),ROOT/'by_seed_metrics.csv')
    strat_results(new)
    risk_stability(new,npzs)
    required=summary[(summary.mechanism.eq('mcar'))&(summary.rate.isin([0.,.7]))]
    print(required[['rate','route','macro_f1','mae','brier','coverage','width']].round(4).to_string(index=False))


if __name__=='__main__':
    main()

