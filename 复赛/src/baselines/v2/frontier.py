"""Frontier experiments after the first planned V2 round."""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from experiment import MECHANISMS, NAMES, positions, product_arrays
from geometry import close_constraints, order_statistic
from v1src.data import PROJECT, RATES, csv_save, load_data, rule_project
from v1src.models import make_masks, masked, scale_from_train
from v2models import fit_routes


def support_upper(train, point, shape):
    u=np.quantile(train,.93,axis=0)
    if shape=='upper_adapt':
        u=np.maximum(point+.13,u+.63*(point-train.mean(axis=0)))
    elif shape=='upper_local_tail':
        q75=np.quantile(train,.75,axis=0)
        # An affine correction reflects higher tails when the predicted level is high.
        ratio=np.clip((point+.28)/(q75+.28),.70,1.7)
        u=np.maximum(point+.1,.65*u+.35*u*ratio)
    elif shape!='upper_static':
        raise ValueError(shape)
    return np.broadcast_to(u,point.shape).clip(0,6)


def support_box(train,ycal,mu_cal,mu_test,shape,edges):
    """Conformal upper-tail allocation anchored to the legal zero lower bound."""
    s=np.sqrt(np.std(train,axis=0).clip(.14,None))
    u_cal=support_upper(train,mu_cal,shape)
    unc=((ycal-u_cal)/s).max(axis=1)
    q=max(0,order_statistic(unc))
    upper=np.minimum(6,support_upper(train,mu_test,shape)+q*s)
    lower=np.zeros_like(upper)
    lo,hi=close_constraints(lower,upper,edges)
    return lo,hi,q


def fit_margin(x,S,chemistry,head):
    clouds=chemistry.posterior(x)
    K=head.gram(clouds)
    clf=OneVsRestClassifier(SVC(kernel='precomputed',C=2.8,class_weight='balanced'),n_jobs=1)
    clf.fit(K,S)
    return clf


def margin_probability(clf,head,clouds,n_styles):
    decision=clf.decision_function(head.gram(clouds))
    p=np.full((len(decision),n_styles),-22.)
    p[:,clf.classes_]=decision
    return softmax(p/.60,axis=1)


def loaded_folds(root):
    paths=(root/'folds',PROJECT/'results_second/folds')
    return {p.stem:p for d in paths for p in d.glob('r*_f*.json')}


def event_decision(cal_prob, cal_true, test_prob):
    yes=cal_true.astype(bool)
    q1=order_statistic(1-cal_prob[yes])
    q0=order_statistic(cal_prob[~yes])
    accept1=(1-test_prob)<=q1
    accept0=test_prob<=q0
    empty=~accept1&~accept0
    return accept0|empty,accept1|empty


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alternate',action='store_true')
    config=parser.parse_args()
    prefix='frontier_alt_' if config.alternate else 'frontier_'
    data=load_data()
    X,S,Y,V,origin=product_arrays(data)
    out=PROJECT/'results'
    parts=json.loads((out/'partitions.json').read_text('utf-8'))
    evidence=loaded_folds(out)
    intervals=[]
    interval_detail=[]
    margin_rows=[]
    deferral=[]
    for f in (parts[9:] if config.alternate else parts[:9]):
        key=f"r{f['repeat']}_f{f['fold']}"
        prev=json.loads(evidence[key].read_text('utf-8'))['choice']
        g=positions(data,f)
        i,t,c=g['dev'],g['test'],g['calibration']
        need={'kernel',prev['sensory'],prev['style']}
        if 'pool' in need:
            need|={'boost','gaussian'}
            need.remove('pool')
        au=make_masks(X[i],origin,'mcar',f['seed']+500)
        fit=fit_routes(X[i],S[i],Y[i],V[i],len(data.class_names),au,
                       tuple(s for s in NAMES if s in need))
        clf=fit_margin(X[i],S[i],fit['kernel'].chemistry,fit['kernel'].style)
        med,sc,_,_=scale_from_train(X[i])
        for k,m in enumerate(MECHANISMS):
            mc=make_masks(X[c],origin,m,f['seed']+70+k,med,sc)
            mt=make_masks(X[t],origin,m,f['seed']+80+k,med,sc)
            for rate in RATES:
                if m!='mcar' and rate==0:
                    continue
                a,b=masked(X[c],mc[rate]),masked(X[t],mt[rate])
                chem=fit['kernel'].chemistry
                ca,cb=chem.posterior(a),chem.posterior(b)
                pcal=fit['kernel'].risk.predict(ca)[:,1].clip(.01,.99)
                ptst=fit['kernel'].risk.predict(cb)[:,1].clip(.01,.99)
                no,yes=event_decision(pcal,V[c]>1.,ptst)
                deferral.append(pd.DataFrame({'beer':data.x.index[t],'repeat':f['repeat'],'fold':f['fold'],
                                              'mechanism':m,'rate':rate,'truth':V[t]>1.,
                                              'decision':np.where(no&yes,'review',np.where(yes,'alert','no_alert')),
                                              'covered':np.where(V[t]>1.,yes,no)}))
                def pred(name,x,cloud):
                    if name=='pool':
                        pg,yg,rg=fit['kernel'].predict(x,cloud)
                        pt,yt,rt=fit['boost'].predict(x,cloud)
                        pl=fit['gaussian'].style.predict(x)
                        w=.52-.46*rate
                        return w*pt+(1-w)*(.65*pg+.35*pl),(.46-.30*rate)*yt+(.54+.30*rate)*yg
                    p,y,_=fit[name].predict(x,cloud)
                    return p,y
                base_style=pred(prev['style'],b,cb)[0]
                u=margin_probability(clf,fit['kernel'].style,cb,len(data.class_names))
                for tag,prob in [('margin_svm',u),('margin_blend',.62*base_style+.38*u),('prior_selected',base_style)]:
                    margin_rows.append(pd.DataFrame({'beer':data.x.index[t],'repeat':f['repeat'],'fold':f['fold'],
                                  'mechanism':m,'rate':rate,'style':S[t],'guess':prob.argmax(axis=1),'technique':tag,
                                  'truth_probability':prob[np.arange(len(t)),S[t]]}))
                yc=rule_project(pred(prev['sensory'],a,ca)[1],data.rules)
                yt=rule_project(pred(prev['sensory'],b,cb)[1],data.rules)
                for shape in ('upper_static','upper_adapt','upper_local_tail'):
                    lo,hi,q=support_box(Y[i],Y[c],yc,yt,shape,data.rules)
                    b_covered=((Y[t]>=lo-1e-9)&(Y[t]<=hi+1e-9))
                    intervals.append(pd.DataFrame({'beer':data.x.index[t],'repeat':f['repeat'],'fold':f['fold'],
                                      'mechanism':m,'rate':rate,'technique':shape,'coverage':b_covered.all(axis=1),
                                      'marginal':b_covered.mean(axis=1),'width':(hi-lo).mean(axis=1),'q':q}))
                    interval_detail.append({'beer':data.x.index[t].to_numpy(),
                                      'repeat':np.repeat(f['repeat'],len(t)),'fold':np.repeat(f['fold'],len(t)),
                                      'mechanism':np.repeat(m,len(t)),'rate':np.repeat(rate,len(t)),
                                      'technique':np.repeat(shape,len(t)),'width':(hi-lo).mean(axis=1),
                                      'lo':lo.astype('float32'),'hi':hi.astype('float32')})
        print('frontier',key,flush=True)
    a,b=pd.concat(intervals,ignore_index=True),pd.concat(margin_rows,ignore_index=True)
    csv_save(a,out/(prefix+'interval_by_product.csv'))
    csv_save(b,out/(prefix+'margin_by_product.csv'))
    csv_save(a.groupby(['mechanism','rate','technique']).agg(coverage=('coverage','mean'),width=('width','mean'),
              marginal=('marginal','mean')).reset_index(),out/(prefix+'intervals.csv'))
    np.savez_compressed(out/(prefix+'intervals_bounds.npz'),
                        **{k:np.concatenate([d[k] for d in interval_detail]) for k in interval_detail[0]})
    own=[]
    for (m,r,k),d in b.groupby(['mechanism','rate','technique']):
        own.append({'mechanism':m,'rate':r,'technique':k,
                    'macro_f1':f1_score(d['style'],d.guess,average='macro',zero_division=0),
                    'accuracy':float((d['style']==d.guess).mean()),
                    'logloss':float(-np.log(d.truth_probability.clip(1e-8,1)).mean())})
    csv_save(pd.DataFrame(own),out/(prefix+'margins.csv'))
    csv_save(pd.concat(deferral,ignore_index=True),out/(prefix+'risk_sets.csv'))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

