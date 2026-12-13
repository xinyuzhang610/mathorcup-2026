"""Fit the V2 research predictor and save a provenance-bearing model bundle."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from experiment import MECHANISMS, NAMES, SCENARIOS, THRESH, choose_with_fit, eval_routes, product_arrays
from frontier import fit_margin, support_box
from geometry import order_statistic
from v1src.data import PROJECT, RISK_FIELDS, csv_save, json_save, load_data
from v1src.models import make_masks, masked, scale_from_train
from v1src.warning import reserve
from v2models import fit_routes


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=PROJECT/'results')
    cli.add_argument('--default-geometry',choices=('symmetric','upper_static','upper_adapt','upper_local_tail'),default='upper_static')
    args=cli.parse_args()
    o=args.out
    o.mkdir(exist_ok=True,parents=True)
    data=load_data()
    X,S,Y,V,origin=product_arrays(data)
    seed=49193
    ids=np.arange(len(X))
    dev,c=reserve(ids,S,seed+17,.24)
    fit,val=reserve(dev,S,seed+23,.24)
    parts={'fit':fit,'validation':val}
    ix=[data.y.columns.get_loc(f) for f in RISK_FIELDS]
    choice,shape,inner=choose_with_fit({'seed':seed},parts,X,S,Y,V,origin,ix,data)
    masks=make_masks(X[dev],origin,'mcar',seed+500)
    routes=fit_routes(X[dev],S[dev],Y[dev],V[dev],len(data.class_names),masks,NAMES[:-1])
    margin=fit_margin(X[dev],S[dev],routes['kernel'].chemistry,routes['kernel'].style)
    median,scale,_,_=scale_from_train(X[dev])
    cal_masks={m:make_masks(X[c],origin,m,seed+70+k,median,scale) for k,m in enumerate(MECHANISMS)}
    evidence={}
    for m,r in SCENARIOS:
        xc=masked(X[c],cal_masks[m][r])
        cal,var,_=eval_routes(routes,xc,data.rules,r)
        yhat=cal[choice['sensory']][1]
        scale=Y[dev].std(axis=0).clip(.15,None)
        q=order_statistic((np.abs(Y[c]-yhat)/scale).max(axis=1))
        kernel_prob=cal['kernel'][2][:,1]
        yes=V[c]>1
        e={'residual':Y[c][:,ix]-yhat[:,ix],
           'symmetric_q':q,'scale':scale,'risk_q0':order_statistic(kernel_prob[~yes]),
           'risk_q1':order_statistic(1-kernel_prob[yes]),'support':{}}
        for sh in ('upper_static','upper_adapt','upper_local_tail'):
            _,_,q_u=support_box(Y[dev],Y[c],yhat,yhat,sh,data.rules)
            e['support'][sh]=q_u
        evidence[(m,r)]=e
    model={'routes':routes,'margin_model':margin,'choice':choice,'source_hashes':data.provenance,'fields':data.x.columns.tolist(),
           'sensory':data.y.columns.tolist(),'class_names':data.class_names,'rules':data.rules,'train_y':Y[dev],
           'riski':ix,'prior':(V[dev,None]>THRESH).mean(axis=0),'calibration':evidence,
           'default_geometry':args.default_geometry,'train':data.x.index[dev].tolist(),'calibrate':data.x.index[c].tolist(),
           'status':'Research prototype; conditional same-product-distribution evidence only.'}
    joblib.dump(model,o/'v2_model.joblib',compress=3)
    csv_save(inner,o/'release_inner_selection.csv')
    meta={k:model[k] for k in ('choice','default_geometry','source_hashes','train','calibrate','status')}
    json_save(o/'model_card.json',meta)
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

