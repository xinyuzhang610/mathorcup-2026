"""Predict style, panel mean, calibrated interval, and proxy from chemistry only."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiment import MECHANISMS, THRESH, eval_routes, severity_risk
from frontier import margin_probability, support_upper
from geometry import close_constraints
from v1src.data import PROJECT, RATES, csv_save, json_save


def predict_file(model, source, out, mechanism, rate, geometry, style_head='selected'):
    raw=pd.read_csv(source,dtype={'beer':str})
    if raw.empty:
        raise ValueError('empty input CSV')
    cols=model['fields']
    if not set(cols).intersection(raw.columns):
        raise ValueError('no recognized attachment-1 chemical fields')
    X=raw.reindex(columns=cols).apply(pd.to_numeric,errors='raise').to_numpy(float)
    if np.isinf(X).any():
        raise ValueError('infinite chemical values are not supported')
    evidence=model['calibration'][(mechanism,rate)]
    choice=model['choice']
    rv,variance,_=eval_routes(model['routes'],X,model['rules'],rate)
    styles=rv[choice['style']][0]
    if style_head=='margin':
        kernel=model['routes']['kernel']
        styles=margin_probability(model['margin_model'],kernel.style,kernel.chemistry.posterior(X),len(model['class_names']))
    sens=rv[choice['sensory']][1]
    emper,shrunk=severity_risk(sens[:,model['riski']],evidence['residual'],model['prior'])
    risk={k:v[2] for k,v in rv.items()}
    risk.update({'residual':emper,'residual_shrink':shrunk,
                 'pool_risk':.33*rv['pool'][2]+.34*emper+.33*model['prior']})
    # Sorting ensures the displayed event probabilities decrease as the threshold increases.
    severity=np.sort(risk[choice['proxy']],axis=1)[:,::-1]
    if geometry=='symmetric':
        radius=evidence['symmetric_q']*evidence['scale']
        lo,hi=np.maximum(0,sens-radius),np.minimum(6,sens+radius)
    else:
        s=np.sqrt(np.std(model['train_y'],axis=0).clip(.14,None))
        upper=np.minimum(6,support_upper(model['train_y'],sens,geometry)+evidence['support'][geometry]*s)
        lo,hi=close_constraints(np.zeros_like(upper),upper,model['rules'])
    kernel_prob=rv['kernel'][2][:,1]
    can_yes=(1-kernel_prob)<=evidence['risk_q1']
    can_no=kernel_prob<=evidence['risk_q0']
    suggestion=np.select([can_yes&~can_no,can_no&~can_yes],['alert','no_alert'],default='review')
    ids=raw['beer'].to_numpy() if 'beer' in raw else np.arange(1,len(raw)+1)
    missing=1-np.isfinite(X).mean(axis=1)
    final=pd.DataFrame({'beer_or_input_row':ids,'style':np.asarray(model['class_names'])[styles.argmax(axis=1)],
                       'p_style_max':styles.max(axis=1),'proxy_decision':suggestion,'actual_missing':missing,
                       'rate_compatible':np.abs(missing-rate)<=.12,'chemical_uncertainty':variance})
    s=pd.DataFrame(styles,columns=['P_style_'+k for k in model['class_names']])
    for j,t in enumerate(THRESH):
        final['P_panel_proxy_gt_'+str(t)]=severity[:,j]
    out.mkdir(exist_ok=True,parents=True)
    csv_save(pd.concat([final,s],axis=1),out/'style_and_proxy.csv')
    csv_save(pd.DataFrame({
        'beer_or_input_row':np.repeat(ids,len(model['sensory'])),
        'attribute':np.tile(model['sensory'],len(ids)),
        'score_mean':sens.ravel(),'joint_set_lo':lo.ravel(),'joint_set_hi':hi.ravel(),
    }),out/'sensation.csv')
    json_save(out/'conditions.json',{'geometry':geometry,'mechanism':mechanism,'nominal_added_rate':rate,
              'joint_nominal':.90,'risk_probability_target':'any of five panel means exceeds threshold',
              'risk_set_function':'class-conditional conformal set around a locked kernel risk model',
              'heads':choice|{'style':choice['style'] if style_head=='selected' else 'exploratory_margin'},
              'status':model['status'],'risk_thresholds':THRESH.tolist()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--model',type=Path,default=PROJECT/'results/v2_model.joblib')
    p.add_argument('--out',type=Path,default=PROJECT/'demo')
    p.add_argument('--mechanism',choices=MECHANISMS,default='mcar')
    p.add_argument('--rate',choices=RATES,type=float,default=.0)
    p.add_argument('--geometry',choices=('symmetric','upper_static','upper_adapt','upper_local_tail'))
    p.add_argument('--style-head',choices=('selected','margin'),default='selected')
    args=p.parse_args()
    if args.mechanism!='mcar' and args.rate==0:
        p.error('0% scenario uses the mcar baseline')
    model=joblib.load(args.model)
    predict_file(model,args.input,args.out,args.mechanism,args.rate,args.geometry or model['default_geometry'],args.style_head)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

