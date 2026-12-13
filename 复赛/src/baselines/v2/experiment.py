"""Paired V1 partitions plus a separate-seed stability repeat."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v1src.data import PROJECT, RATES, RISK_FIELDS, RISK_THRESHOLDS, csv_save, json_save, load_data, rule_project
from v1src.models import MECHANISMS, make_masks, masked, scale_from_train
from v1src.warning import reserve
from v2models import fit_routes, clean_prob
from geometry import Shape, regions


REFERENCE=PROJECT/'reference_v1/results'
SCENARIOS=[(m,r) for m,r in product(MECHANISMS,RATES) if m=='mcar' or r>0.]
NAMES=('prior','kernel','mean_kernel','flat_kernel','gaussian','overlap','boost','pool')
THRESH=np.asarray(RISK_THRESHOLDS)
STYLE_SELECT=('kernel','gaussian','overlap','boost','pool')
SENS_SELECT=('kernel','mean_kernel','flat_kernel','boost','pool')
RISK_SELECT=('prior','kernel','flat_kernel','boost','residual','residual_shrink','pool_risk')


def product_arrays(data):
    return (data.x.to_numpy(),pd.Categorical(data.style,categories=data.class_names).codes.astype(int),
            data.y.to_numpy(),data.proxy.to_numpy(),data.meta['origin'].fillna('unknown').to_numpy())


def positions(data, fold):
    lookup={int(k):j for j,k in enumerate(data.x.index)}
    groups={name:np.array([lookup[i] for i in fold[name+'_beers']]) for name in
            ('fit','validation','dev','calibration','test')}
    roles=[set(groups[k]) for k in ('fit','validation','calibration','test')]
    if sum(map(len,roles))!=len(set.union(*roles)) or set(groups['dev'])!=roles[0]|roles[1]:
        raise ValueError('product leakage across fit/validation/calibration/test')
    return groups


def eval_routes(routes,x,rules,rate):
    start=perf_counter()
    chem=routes['kernel'].chemistry
    cloud=chem.posterior(x)
    orig=chem.transform(x)
    raw={}
    for name,model in routes.items():
        if name in ('gaussian','overlap') and 'kernel' in raw:
            # Their style heads differ; sensory/risk predictions are exactly the kernel heads.
            if name=='gaussian':
                p=model.style.predict(x)
            else:
                common=np.isfinite(orig[:,None,:])&np.isfinite(model.library[None,:,:])
                delta=np.nan_to_num(orig[:,None,:]-model.library[None,:,:])
                denom=np.maximum(common@model.overlap_weights,1e-10)
                similarity=np.exp(-(delta**2@model.overlap_weights)/denom/.78)*(denom/model.overlap_weights.sum())**.35
                k=model.target_codes
                p=clean_prob((similarity@k)/np.sqrt(k.sum(axis=0)+2)+.035*model.class_prior)
            raw[name]=(p,raw['kernel'][1],raw['kernel'][2])
        else:
            p,y,risk=model.predict(x,cloud,orig)
            raw[name]=(p,rule_project(y,rules),risk)
    # Two distinctly different likelihoods plus tree evidence; higher loss of
    # chemistry shifts weight from trees toward explicit missingness models.
    pg,yg,rg=raw['kernel']
    tree,yt,rt=raw['boost']
    pl=raw['gaussian'][0]
    wt=.52-.46*rate
    p=clean_prob(wt*tree+(1-wt)*(.65*pg+.35*pl))
    y=rule_project((.46-.30*rate)*yt+(.54+.30*rate)*yg,rules)
    raw['pool']=(p,y,.5*rg+.5*rt)
    return raw,cloud[1].mean(axis=1),perf_counter()-start


def macro_loss(prob,lab):
    log=-np.log(prob[np.arange(len(lab)),lab].clip(1e-8,1))
    return np.mean([log[lab==cls].mean() for cls in np.unique(lab)])


def severity_risk(point,residuals,prior,leave_out=False):
    # Resample five-dimensional vectors, not each descriptor independently.
    s=(point[:,None,:]+residuals[None,:,:]).max(axis=2)
    events=s[:,:,None]>THRESH
    if leave_out:
        keep=~np.eye(len(s),dtype=bool)
        count=np.sum(events & keep[:,:,None],axis=1)
        prob=(count+.5)/(len(residuals))
    else:
        prob=(events.sum(axis=1)+.5)/(len(residuals)+1)
    return prob,.53*prob+.47*prior


def inner_select(A, yval, sev, sy, indices, prior):
    w=[]
    for rate, (p,variance,t) in A.items():
        for name,(style,sensory,risk) in p.items():
            f1=f1_score(sy,style.argmax(axis=1),labels=np.unique(sy),average='macro',zero_division=0)
            w.append({'rate':rate,'task':'style','method':name,'loss':1-f1+.12*macro_loss(style,sy)})
            w.append({'rate':rate,'task':'sensory','method':name,'loss':np.abs(sensory-yval).mean()})
    choices={}
    v=pd.DataFrame(w)
    for task,choices_set in [('style',STYLE_SELECT),('sensory',SENS_SELECT)]:
        q=v[(v.task==task)&v.method.isin(choices_set)]
        choices[task]=q.groupby('method').loss.mean().idxmin()
    risks=[]
    for rate,(p,_,_) in A.items():
        yhat=p[choices['sensory']][1][:,indices]
        emp,shrink=severity_risk(yhat,yval[:,indices]-yhat,prior,leave_out=True)
        preds={name:p[name][2] for name in ('prior','kernel','flat_kernel','boost')}
        preds.update({'residual':emp,'residual_shrink':shrink,'pool_risk':.33*p['pool'][2]+.34*emp+.33*prior})
        for name,prob in preds.items():
            risks.append({'rate':rate,'task':'proxy','method':name,'loss':np.mean((prob[:,1]-(sev>1.))**2)})
    r=pd.DataFrame(risks)
    choices['proxy']=r[r.method.isin(RISK_SELECT)].groupby('method').loss.mean().idxmin()
    return choices,pd.concat([v,r],ignore_index=True)


def choose_with_fit(fold,g,X,S,Y,V,origin,indices,data):
    i,j=g['fit'],g['validation']
    mask=make_masks(X[i],origin,'mcar',fold['seed']+100)
    warm=fit_routes(X[i],S[i],Y[i],V[i],len(data.class_names),mask,NAMES[:-1])
    val=make_masks(X[j],origin,'mcar',fold['seed']+200)
    A={r:eval_routes(warm,masked(X[j],val[r]),data.rules,r) for r in RATES}
    choices, table=inner_select(A,Y[j],V[j],S[j],indices,(V[i,None]>THRESH).mean(axis=0))
    shapes={r:Shape.fit(Y[j],A[r][0][choices['sensory']][1],data.rules,A[r][1]) for r in RATES}
    return choices,shapes,table


def run_fold(data,fold,arrays,output,pack_for=None):
    X,S,Y,V,origin=arrays
    g=positions(data,fold)
    c,dev,t=g['calibration'],g['dev'],g['test']
    ix=[data.y.columns.get_loc(name) for name in RISK_FIELDS]
    wall=perf_counter()
    choice,shapes,inner=choose_with_fit(fold,g,X,S,Y,V,origin,ix,data)
    aug=make_masks(X[dev],origin,'mcar',fold['seed']+500)
    fit=fit_routes(X[dev],S[dev],Y[dev],V[dev],len(data.class_names),aug,NAMES[:-1])
    median,scale,_,_=scale_from_train(X[dev])
    masks_cal={m:make_masks(X[c],origin,m,fold['seed']+70+k,median,scale) for k,m in enumerate(MECHANISMS)}
    masks_test={m:make_masks(X[t],origin,m,fold['seed']+80+k,median,scale) for k,m in enumerate(MECHANISMS)}
    p_prior=(V[dev,None]>THRESH).mean(axis=0).clip(.004,.996)
    details=defaultdict(list)
    tb=[]
    components={}
    for m,r in SCENARIOS:
        q_cal=masked(X[c],masks_cal[m][r])
        q=masked(X[t],masks_test[m][r])
        cal,cv,_=eval_routes(fit,q_cal,data.rules,r)
        test,tv,latency=eval_routes(fit,q,data.rules,r)
        p=test[choice['style']][0]
        y=test[choice['sensory']][1]
        y_cal=cal[choice['sensory']][1]
        residual=Y[c][:,ix]-y_cal[:,ix]
        emp,shrunk=severity_risk(y[:,ix],residual,p_prior)
        pr={name:test[name][2] for name in ('prior','kernel','flat_kernel','boost')}
        pr.update({'residual':emp,'residual_shrink':shrunk,'pool_risk':.33*test['pool'][2]+.34*emp+.33*p_prior})
        risk=pr[choice['proxy']]
        bounds, cut=regions(Y[c],y_cal,cv,y,tv,Y[dev],shapes[r])
        truth=Y[t]
        forecast_info={'mechanism':m,'rate':r,'repeat':fold['repeat'],'fold':fold['fold']}
        for name,(ps,yp,rp) in {**test,'v2_selected':(p,y,risk)}.items():
            tb.append(pd.DataFrame({
                'beer':data.x.index[t],**forecast_info,'route':name,'style':S[t],'guess':ps.argmax(axis=1),
                'macro_component':-np.log(ps[np.arange(len(t)),S[t]].clip(1e-8,1)),
                'mae':np.abs(yp-truth).mean(axis=1),'risk':rp[:,1],'event':V[t]>1,
                'variance':tv,'chemical_visible':np.isfinite(q).sum(axis=1)}))
        for name,rp in pr.items():
            tb.append(pd.DataFrame({'beer':data.x.index[t],**forecast_info,'route':'risk_'+name,
                                        'risk':rp[:,1],'event':V[t]>1}))
        for name,(lo,hi) in bounds.items():
            contained=((truth>=lo-1e-9)&(truth<=hi+1e-9))
            aux={'coverage':contained.all(axis=1),'marginal':contained.mean(axis=1),'width':(hi-lo).mean(axis=1)}
            if name=='gap_card':
                aux['region_coverage']=shapes[r].score(truth,y,tv,True)<=cut['gap_card']+1e-9
            tb.append(pd.DataFrame({'beer':data.x.index[t],**forecast_info,'route':'interval_'+name,**aux}))
            details[name+'_lo'].append(lo.astype('float32'))
            details[name+'_hi'].append(hi.astype('float32'))
        det={'beer':data.x.index[t].to_numpy(),'mechanism':np.repeat(m,len(t)),'rate':np.repeat(r,len(t)),
             'repeat':np.repeat(fold['repeat'],len(t)),'fold':np.repeat(fold['fold'],len(t)),
             'p_style':p.astype('float32'),'yhat':y.astype('float32'),'truth':truth.astype('float32'),
             'severity':V[t].astype('float32'),'risk':risk.astype('float32'),
             'risk_residual_shrink':shrunk.astype('float32'),'style_true':S[t].astype('int16'),
             'visible':np.isfinite(q).sum(axis=1),'posterior_variance':tv.astype('float32')}
        for key,val in det.items():
            details[key].append(val)
        components[(m,r)]={'cut':cut,'residual':residual,'prior':p_prior,'n_cal':len(c),'prediction_s':latency}
    elapsed=perf_counter()-wall
    fold_code=f"r{fold['repeat']}_f{fold['fold']}"
    saved={key:np.concatenate(values,axis=0) for key,values in details.items()}
    csv_save(pd.concat(tb,ignore_index=True),output/f'{fold_code}.csv')
    csv_save(inner,output/f'{fold_code}_selection.csv')
    np.savez_compressed(output/f'{fold_code}.npz',**saved)
    evidence={'choice':choice,'time_seconds':round(elapsed,3),'fold':fold_code,
              'calibration_n':len(c),'test_n':len(t),'development_n':len(dev),
              'components':[{ 'mechanism':m,'rate':r,'card_q':v['cut']['card'],
                             'gap_q':v['cut']['gap_card'],'prediction_s':v['prediction_s']}
                            for (m,r),v in components.items()]}
    json_save(output/f'{fold_code}.json',evidence)
    if pack_for is not None:
        joblib.dump({'routes':fit,'choice':choice,'shape':shapes,'components':components,'rules':data.rules,
                     'columns':data.x.columns.tolist(),'classes':data.class_names,'sensory':data.y.columns.tolist(),
                     'risk_columns':ix,'training_ids':data.x.index[dev].tolist(),'calibration_ids':data.x.index[c].tolist(),
                     'test_ids':data.x.index[t].tolist(),'validation_status':'representative frozen outer fold'},pack_for,compress=3)
    print(f'{fold_code} {choice} {elapsed:.1f}s',flush=True)


def alternative_partition(data,arrays):
    X,S,_,_,_=arrays
    ids=data.x.index
    seed=58301
    for k,(a,test) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(X,S)):
        dev,cal=reserve(a,S,seed+17+k*37,.20)
        it,va=reserve(dev,S,seed+23+k*37,.23)
        parts={'fit':it,'validation':va,'dev':dev,'calibration':cal,'test':test}
        yield {'repeat':3,'fold':k,'seed':seed+37*k,**{name+'_beers':ids[idx].tolist() for name,idx in parts.items()}}


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--output',type=Path,default=PROJECT/'results')
    arg.add_argument('--folds',default='all')
    arg.add_argument('--resume',action='store_true')
    a=arg.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    sub=a.output/'folds'
    sub.mkdir(exist_ok=True)
    data=load_data()
    arr=product_arrays(data)
    part=json.loads((REFERENCE/'q2_partitions.json').read_text('utf-8'))+list(alternative_partition(data,arr))
    json_save(a.output/'partitions.json',part)
    json_save(a.output/'schema.json',{'style':data.class_names,'sensory':data.y.columns.tolist(),'chemical':data.x.columns.tolist(),
                                      'card_edges':data.rules})
    for i,f in enumerate(part):
        code=f"r{f['repeat']}_f{f['fold']}"
        if a.folds!='all' and i not in set(map(int,a.folds.split(','))):
            continue
        if a.resume and all((sub/(code+ext)).is_file() for ext in ('.csv','.npz','.json','_selection.csv')):
            continue
        run_fold(data,f,arr,sub,a.output/'evaluated_representative_fold.joblib' if i==0 else None)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

