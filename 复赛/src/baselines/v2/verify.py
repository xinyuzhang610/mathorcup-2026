"""Check V2 numerics, exact geometry, V1 integrity and independent CLI use."""

from pathlib import Path
import ast
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from analyze import REF, SOURCES, load_new
from geometry import close_constraints
from v1src.data import PROJECT, csv_save, digest, json_save, load_data
from v1src.models import make_masks, scale_from_train
from v2models import FactorChemistry, mean_kernel


R=PROJECT/'results'


def geometry_against_lp():
    edges=((0,1),(0,2),(2,3))
    gaps0=np.array([[.1,0.,0.]])
    gaps1=np.array([[.8,1.2,.4]])
    lo0=np.array([[1.0,0.6,0.55,0.]])
    hi0=np.array([[2.2,1.5,1.4,1.]])
    lo,hi=close_constraints(lo0,hi0,edges,gaps0,gaps1)
    A=[]
    b=[]
    for j,(p,c) in enumerate(edges):
        x=np.zeros(4); x[p]=1.; x[c]=-1.
        A.extend([x,-x]); b.extend([gaps1[0,j],-gaps0[0,j]])
    for j in range(4):
        unit=np.eye(4)[j]
        bound=list(zip(lo0[0],hi0[0],strict=True))
        a=linprog(unit,A_ub=A,b_ub=b,bounds=bound,method='highs')
        b0=linprog(-unit,A_ub=A,b_ub=b,bounds=bound,method='highs')
        assert a.success and b0.success
        np.testing.assert_allclose([a.fun,-b0.fun],[lo[0,j],hi[0,j]],atol=1e-9)


def mixture_against_lp():
    e=pd.read_csv(R/'q1_mixture_envelopes.csv')
    base=pd.read_csv(R/'q1_reference_style_effects.csv')
    for field in ('body','aftertaste','acetaldehyde_mg_L','ethyl_octanoate'):
        x=base[base.field.eq(field)]
        c=x.effect.to_numpy()
        outside=(~x['style'].isin(['Blond','Pils/Lager'])).to_numpy(int)
        for eps in (0.,.5,1.):
            b=e[e.field.eq(field)&e.outside_radius.eq(eps)].iloc[0]
            res1=linprog(c,A_ub=[outside],b_ub=[eps],A_eq=[np.ones(len(c))],b_eq=[1],bounds=(0,None))
            res2=linprog(-c,A_ub=[outside],b_ub=[eps],A_eq=[np.ones(len(c))],b_eq=[1],bounds=(0,None))
            assert res1.success and res2.success
            np.testing.assert_allclose([b.effect_lo,b.effect_hi],[res1.fun,-res2.fun],atol=1e-9)


def masks_and_predictions(data):
    new,files=load_new()
    assert len(files)==12
    assert len(new[new.route.eq('v2_selected')])==10_000
    main=new[new.route.eq('v2_selected') & new.repeat.lt(3)]
    assert len(main)==7500
    keys=['repeat','fold','mechanism','rate','beer']
    fold_list=json.loads((R/'partitions.json').read_text('utf-8'))
    X=data.x.to_numpy()
    orig=data.meta.origin.fillna('unknown').to_numpy()
    ids={int(b):i for i,b in enumerate(data.x.index)}
    seen=0
    for f in fold_list:
        calc=lambda k:np.array([ids[b] for b in f[k+'_beers']])
        fit,validation,cal,test,dev=[calc(k) for k in ('fit','validation','calibration','test','dev')]
        assert len(set(np.concatenate((fit,validation,cal,test))))==len(X)
        assert set(fit)|set(validation)==set(dev)
        med,scale,*_=scale_from_train(X[dev])
        original=np.isfinite(X[test]).sum(axis=1)
        for j,m in enumerate(('mcar','by_origin','mnar_low')):
            masks=make_masks(X[test],orig,m,f['seed']+80+j,med,scale)
            for r,hidden in masks.items():
                if r==0 and m!='mcar':
                    continue
                table=new[new.route.eq('v2_selected')&new.repeat.eq(f['repeat'])&new.fold.eq(f['fold'])&
                          new.mechanism.eq(m)&new.rate.eq(r)]
                a=table.set_index('beer').loc[data.x.index[test],'chemical_visible']
                np.testing.assert_array_equal(a.to_numpy(),original-hidden.sum(axis=1))
                seen+=len(a)
    assert seen==10000
    frames=[]
    for p in files:
        with np.load(p,allow_pickle=False) as n:
            assert n['yhat'].shape[1]==40 and n['p_style'].shape[1]==22
            np.testing.assert_allclose(n['p_style'].sum(axis=1),1.,atol=1e-6)
            truth=n['truth']; point=n['yhat']
            for a,b in data.rules:
                assert np.all(point[:,a]+1e-6>=point[:,b])
            assert np.all(n['gap_card_lo']<=n['gap_card_hi']+1e-6)
            records={k:n[k] for k in keys}
            records.update(guess=n['p_style'].argmax(axis=1),style=n['style_true'],mae=np.abs(truth-point).mean(axis=1),
                           brier=(n['risk'][:,1]-(n['severity']>1.))**2)
            frames.append(pd.DataFrame(records))
    all=pd.concat(frames,ignore_index=True)
    assert not all.duplicated(keys).any()
    stats=pd.read_csv(R/'paired_metrics.csv').query("route=='v2_selected'")
    for _,v in stats.iterrows():
        a=all[(all.repeat<3)&all.mechanism.eq(v.mechanism)&all.rate.eq(v.rate)]
        np.testing.assert_allclose([f1_score(a['style'],a.guess,average='macro'),a.mae.mean(),a.brier.mean()],
                                   [v.macro_f1,v.mae,v.brier],atol=1e-6)
    return {'main_folds':9,'stability_folds':3,'held_out_prediction_rows':seen,
            'raw_model_comparison_rows':len(new),'same_derived_v1_masks':True,
            'probability_bounds_and_card_constraints':True}


def demo(data):
    root=PROJECT/'demo'
    root.mkdir(exist_ok=True)
    a=data.x.iloc[:5].copy()
    orig=data.meta.origin.fillna('unknown').to_numpy()
    mask=make_masks(a.to_numpy(),orig,'mcar',74204)[.7]
    for label,frame,rate,head in [('full',a,0.,'selected'),
                                   ('random70',a.mask(mask),.7,'margin')]:
        path=root/(label+'_input.csv')
        csv_save(frame.reset_index(),path)
        subprocess.run([sys.executable,'-X','utf8','-B',str(PROJECT/'predict.py'),str(path),'--out',str(root/label),
                        '--rate',str(rate),'--style-head',head],check=True,cwd=PROJECT)
        d=pd.read_csv(root/label/'style_and_proxy.csv')
        e=pd.read_csv(root/label/'sensation.csv')
        assert len(d)==5 and len(e)==200
        p=d.filter(like='P_panel_proxy')
        assert p.ge(0).all().all() and p.le(1).all().all() and np.all(np.diff(p,axis=1)<=1e-7)
        np.testing.assert_allclose(d.filter(like='P_style_').sum(axis=1),1.,atol=1e-6)
        assert np.all(e['joint_set_lo']<=e['joint_set_hi'])
        assert np.all(e['joint_set_hi']<=6.)
        assert np.all(e['joint_set_lo']>=0.)


def main():
    data=load_data()
    geometry_against_lp()
    mixture_against_lp()
    posterior=FactorChemistry(data.x.iloc[:110].to_numpy())
    x=data.x.iloc[110:135].to_numpy().copy()
    x[:,32:]=np.nan
    c=posterior.posterior(x)
    K=mean_kernel(c,c,np.ones(x.shape[1]))
    np.testing.assert_allclose(K.diagonal(),1.,atol=1e-9)
    lam=float(np.linalg.eigvalsh(K).min())
    assert lam>-1e-8
    QA=masks_and_predictions(data)
    demo(data)
    scripts=[p for p in PROJECT.rglob('*.py') if not any(x.startswith('replay') for x in p.parts)]
    for f in scripts: ast.parse(f.read_text('utf-8'),filename=f.name)
    original=PROJECT.with_name('autonomous_solution')
    status=None
    if (original/'DELIVERY_MANIFEST.json').exists():
        raw=json.loads((original/'DELIVERY_MANIFEST.json').read_text('utf-8'))['deliverables']
        status=all(digest(original/k)==v['sha256'] for k,v in raw.items())
        assert status
    QA.update({'v1_original_match':status,'joint_geometry_checked_with_linear_program':True,
               'mixture_extrema_checked_with_linear_program':True,'posterior_kernel_min_eigenvalue':lam,
               'prediction_cli_starts':'2 fresh processes; 0% default and 70% exploration',
               'python_files_parse':len(scripts),'input_hashes':data.provenance})
    json_save(R/'qa.json',QA)
    print(json.dumps(QA,ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2): main()

