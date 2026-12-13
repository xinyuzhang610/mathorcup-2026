"""Reference-mixture ambiguity, simultaneous stability, and assessor reliability."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v1src.data import EVIDENCE, LOW, PROJECT, RISK_FIELDS, csv_save, json_save, load_data
from v1src.diagnosis import module_values


DRAW=3000
EPSILONS=np.linspace(0,1,21)
CLINICAL=('body','aftertaste','acetaldehyde_mg_L')
CHEMS=('ethyl_octanoate','ethyl_hexanoate','ethyl_acetate','isoamyl_alcohol','DMS')


def beer_panel():
    panel=pd.read_csv(EVIDENCE/'zenodo_v5_raw_sensory.csv',encoding='cp1252').rename(
        columns={'A_ester_fruity':'A_esters_fruity','F_ester_fruity':'F_esters_fruity'})
    return panel


def adjusted_assessors(panel, names, beer):
    design=pd.get_dummies(panel['beer_name']).reindex(columns=beer).to_numpy(float)
    assessor=pd.get_dummies(panel['taster']).to_numpy(float)
    assessor=assessor-assessor.mean(axis=1,keepdims=True)
    x=np.column_stack([design,assessor])
    p=x.shape[1]
    penalty=np.diag([0.]*len(beer)+[4.]*(p-len(beer)))
    theta=np.linalg.solve(x.T@x+penalty,x.T@panel[list(names)].to_numpy())
    return pd.DataFrame(theta[:len(beer)],index=beer,columns=names)


def panel_sensitivity(panel,data,output,rng):
    baseline=panel.groupby('beer_name')[list(data.y.columns)].mean().loc[data.x.index]
    adjusted=adjusted_assessors(panel,data.y.columns,data.x.index)
    bc=baseline.sub(adjusted).abs().mean()
    B=len(baseline)
    candidates=[data.y.columns.get_loc(f) for f in RISK_FIELDS]
    truth_risk=baseline[list(RISK_FIELDS)].max(axis=1).gt(1.).to_numpy()
    probability=[]
    repeated_a,repeated_b=[],[]
    for _,ratings in panel.groupby('beer_name',sort=True):
        y=ratings[list(data.y.columns)].to_numpy()
        n=len(y)
        draw_id=rng.integers(0,n,(1600,n))
        draws=y[draw_id].mean(axis=1)[:,candidates]
        probability.append((draws.max(axis=1)>1.).mean())
        accumulated_a,accumulated_b=[],[]
        for _ in range(100):
            order=rng.permutation(n)
            i=n//2
            accumulated_a.append(y[order[:i]].mean(axis=0))
            accumulated_b.append(y[order[i:]].mean(axis=0))
        repeated_a.append(accumulated_a)
        repeated_b.append(accumulated_b)
    a,b=np.stack(repeated_a),np.stack(repeated_b)
    rows=[]
    for j,field in enumerate(data.y.columns):
        split_pearson=np.array([spearmanr(a[:,k,j],b[:,k,j]).statistic for k in range(a.shape[1])])
        rows.append({'field':field,'split_panel_mae':float(np.abs(a[:,:,j]-b[:,:,j]).mean()),
                     'median_split_panel_spearman':float(np.nanmedian(split_pearson)),
                     'mean_change_assessor_adjustment':float(bc[field])})
    probs=np.asarray(probability)
    item=pd.DataFrame({'beer':data.x.index,'observed_proxy':truth_risk,'bootstrap_panel_risk':probs,
                       'bootstrap_flip_probability':np.where(truth_risk,1-probs,probs),
                       'rating_count':data.counts})
    csv_save(item,output/'q1_panel_proxy_stability.csv')
    csv_save(pd.DataFrame(rows),output/'q1_panel_reliability.csv')
    result={'products':B,'conditional_flip_over_0p2':int(item['bootstrap_flip_probability'].ge(.20).sum()),
            'panel_resampling_variability_mean':float(np.mean(probs*(1-probs))),
            'average_half_panel_mae':float(np.abs(a-b).mean()),
            'variance_type':'conditional resampling of the observed panel; no universal irreducible error bound'}
    return adjusted,result


def boot_mean(values,rng,n=DRAW):
    x=np.asarray(values)
    id0=rng.integers(0,len(x),(n,len(x)))
    with np.errstate(invalid='ignore',divide='ignore'):
        observed=np.isfinite(x[id0])
        sums=np.nansum(x[id0],axis=1)
        counts=observed.sum(axis=1)
        out=np.divide(sums,counts,out=np.broadcast_to(np.nanmean(x,axis=0),sums.shape).copy(),where=counts>0)
    return out


def contrast_regions(data,adjusted,rng,output):
    style=data.style
    low=style.eq(LOW)
    alc=data.calibrated['ethanol..v.v.']
    full=~low & alc.ge(.5)
    reference=full&style.isin(['Blond','Pils/Lager'])
    modules,member=module_values(data,reference)
    calibrated=data.calibrated[['acetaldehyde',*CHEMS]].rename(columns={'acetaldehyde':'acetaldehyde_mg_L'})
    values=calibrated.join(data.y[['body','aftertaste']]).join(modules).join(
        adjusted[['body','aftertaste']].add_suffix('_assessor_adjusted'))
    eligible=style[full].value_counts().loc[lambda s:s>=3].index.tolist()
    ell=values.loc[low].mean().to_numpy()
    ell_boot=boot_mean(values[low],rng)
    R=values.loc[full].groupby(style[full]).mean().loc[eligible].to_numpy()
    Rboot=np.stack([boot_mean(values[full&style.eq(name)],rng) for name in eligible],axis=1)
    D=ell[None,:]-R
    DB=ell_boot[:,None,:]-Rboot
    lower=DB.min(axis=1)
    upper=DB.max(axis=1)
    b,p=[eligible.index(k) for k in ('Blond','Pils/Lager')]
    primary=[values.columns.get_loc(name) for name in CLINICAL]
    se=DB.std(axis=0).clip(.03,None)
    # Joint bootstrap max of studentized component deviations over the three
    # primary endpoints and all eligible reference styles.
    z=np.abs((DB-D)/se)
    q=float(np.quantile(z[:,:,primary].max(axis=(1,2)),.95))
    sty=[]
    rows=[]
    for j,name in enumerate(values.columns):
        lows,ups=[],[]
        for e in EPSILONS:
            # Any nominal Blond/Pils mix, plus at most e mass over all reference styles.
            li=(1-e)*D[[b,p],j].min()+e*D[:,j].min()
            ui=(1-e)*D[[b,p],j].max()+e*D[:,j].max()
            lows.append(li)
            ups.append(ui)
            rows.append({'field':name,'outside_radius':e,'effect_lo':li,'effect_hi':ui,
                         'low_mean':ell[j],'eligible_styles':len(eligible)})
        worst_named=max(D[b,j],D[p,j])
        best_named=min(D[b,j],D[p,j])
        denom_up=D[:,j].max()-worst_named
        denom_down=best_named-D[:,j].min()
        radius=np.nan
        if worst_named<0:
            radius=min(1.,-worst_named/denom_up) if denom_up>0 else 1.
        elif best_named>0:
            radius=min(1.,best_named/denom_down) if denom_down>0 else 1.
        else:
            radius=0.
        strata=D[:,j]
        for k,ref in enumerate(eligible):
            sty.append({'field':name,'style':ref,'effect':strata[k],'reference_mean':R[k,j],
                        'n_reference':int((full&style.eq(ref)).sum()),
                        'bootstrap_q025':np.quantile(DB[:,k,j],.025),'bootstrap_q975':np.quantile(DB[:,k,j],.975),
                        'primary_joint_lo':D[k,j]-q*se[k,j] if j in primary else np.nan,
                        'primary_joint_hi':D[k,j]+q*se[k,j] if j in primary else np.nan})
        rows[-1].update({'radius_to_zero':radius,'boot_range_lo_q025':np.quantile(lower[:,j],.025),
                         'boot_range_hi_q975':np.quantile(upper[:,j],.975)})
    csv_save(pd.DataFrame(rows),output/'q1_mixture_envelopes.csv')
    csv_save(pd.DataFrame(sty),output/'q1_reference_style_effects.csv')
    csv_save(member,output/'q1_module_membership.csv')
    for tags in (['body','aftertaste'],['body','aftertaste','acetaldehyde_mg_L']):
        point=values[tags].join(pd.DataFrame({'style':style,'low':low,'eligible_ref':full&style.isin(eligible)}))
        suffix='joint' if len(tags)==2 else 'scatter'
        csv_save(point.reset_index(),output/f'q1_{suffix}.csv')
    return {'coarse_support':False,'low_n':int(low.sum()),'eligible_other_styles':eligible,
            'joint_max_t_coefficient':q,'joint_family':'three a priori endpoints × 21 eligible reference style means',
            'interval_kind':'cluster bootstrap approximation, not exact or causal identification'}


def external_sensitivity(output,rng):
    external=pd.read_csv(EVIDENCE/'followup_research_data.csv',encoding='latin1')
    fields={'body':'Body fullness','ethyl_acetate':'Ethyl acetate','ethyl_hexanoate':'Ethyl hexanoate',
            'ethyl_octanoate':'Ethyl octanoate','DMS':'Dimethyl sulfide','acetaldehyde':'Acetaldehyde'}
    rows=[]
    for name in ('Blond','Pilsner'):
        f=external[external['style'].eq(name)]
        g=f['low_non_alcohol'].eq('NABLAB')
        for policy in ('authors','measured'):
            low=g if policy=='authors' else g & f['ABV'].lt(.5)
            ref=~g & f['ABV'].ge(.5)
            a,b=f.loc[low,list(fields.values())],f.loc[ref,list(fields.values())]
            dif=boot_mean(a,rng)-boot_mean(b,rng)
            mean=a.mean().to_numpy()-b.mean().to_numpy()
            for j,c in enumerate(fields):
                rows.append({'study':'Schreurs 2026; independent product identity unverified','style':name,
                             'low_definition':policy,'field':c,'n_low':int(low.sum()),'n_control':int(ref.sum()),
                             'loss':mean[j],'lo95':np.quantile(dif[:,j],.025),'hi95':np.quantile(dif[:,j],.975)})
    csv_save(pd.DataFrame(rows),output/'q1_external_direction.csv')


def main():
    out=PROJECT/'results'
    out.mkdir(exist_ok=True)
    data=load_data()
    rng=np.random.default_rng(77882)
    adj,noisy=panel_sensitivity(beer_panel(),data,out,rng)
    result=contrast_regions(data,adj,rng,out)
    external_sensitivity(out,rng)
    json_save(out/'q1_summary.json',result|noisy)
    print(result|noisy,flush=True)


if __name__=='__main__':
    main()

