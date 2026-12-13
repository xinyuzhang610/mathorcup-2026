"""Cross-fitted modular response surfaces and a separate cross-study rank test."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, csv_save, json_save, load

# Only measured molecular identities common to both releases. The last axis has no external chemical counterpart.
GROUPS={
    "ethanol":[("ethanol..v.v.","ABV")],
    "body_solids":[("glycerol","Glycerol"),("protein.g.L.","Protein"),("betaglucan.mg.L.","Betaglucan")],
    "ethyl_esters":[("ethyl_acetate","Ethyl acetate"),("ethyl_hexanoate","Ethyl hexanoate"),("ethyl_octanoate","Ethyl octanoate")],
    "higher_alcohols":[("isoamyl_alcohol","Isoamyl alcohol"),("isobutanol","Isobutanol"),("phenethyl_alcohol","Phenetyl alcohol")],
    "sulfur":[("DMS","Dimethyl sulfide"),("H2S","Hydrogen sulfide"),("MeSH","Methanethiol")],
    "bitterness":[("bitterness","IBU")],
    "acid":[("pH","pH"),("acetic_acid.g.L.","Acetic acid")],
}
TARGETS={"body":"Body fullness","aftertaste":None,"alcohol":"Alcohol","F_esters_all":"Esters taste - overall",
         "sweetness":"Sweetness","dms":"DMS"}
MODULES=list(GROUPS)
PAIRS=[(0,1),(0,2),(1,2),(2,3),(2,4),(0,4),(5,6)]

def axes(train, query, external=False, hide_floor=False):
    axes=[]
    for group,pairs in GROUPS.items():
        rows=[]
        for k,(left,right) in enumerate(pairs):
            key=right if external else left
            reference=train[key].to_numpy(float)
            col=query[key].to_numpy(float)
            if hide_floor and group in ("ethyl_esters","higher_alcohols","sulfur"):
                reference=np.where(reference==0,np.nan,reference)
                col=np.where(col==0,np.nan,col)
            ordered=np.sort(reference[np.isfinite(reference)])
            if not len(ordered):
                rows.append(np.full(len(col),np.nan));continue
            z=(np.searchsorted(ordered,col,"left")+np.searchsorted(ordered,col,"right"))/(2*len(ordered))
            z=np.where(np.isfinite(col),z,np.nan)
            if group=="acid" and k==0:
                z=1-z
            rows.append(z)
        arr=np.stack(rows,axis=1)
        n=np.isfinite(arr).sum(axis=1)
        axes.append(np.divide(np.nansum(arr,axis=1),n,out=np.full(len(query),.5),where=n>0))
    return np.stack(axes,axis=1)

def terms(z,mode):
    out=[];owners=[]
    for j,u in enumerate(z.T):
        t=2*u-1
        out.append(t);owners.append((j,))
        if mode!="linear":
            out.extend([t*t-.33,np.maximum(t-.35,0)-.2,np.maximum(-t-.35,0)-.2])
            owners.extend([(j,)]*3)
    if mode=="interaction":
        for a,b in PAIRS:
            out.append((2*z[:,a]-1)*(2*z[:,b]-1))
            owners.append((a,b))
    return np.column_stack(out),owners

def fit_surface(z,y,mode):
    return Ridge(alpha=3.).fit(terms(z,mode)[0],y)

def predict(model,z,mode):
    return model.predict(terms(z,mode)[0])

def assign(model,delta,owners):
    values=np.zeros((len(MODULES),len(model.intercept_)))
    for j,who in enumerate(owners):
        for group in who:
            values[group]+=delta[j]*model.coef_[:,j]/len(who)
    return values

def run():
    d,_,_,_,_=load()
    raw=d.calibrated
    y=d.y[list(TARGETS)].to_numpy()
    low=d.style.eq("Low/No alcohol").to_numpy()
    full=~low&raw["ethanol..v.v."].ge(.5).to_numpy()
    controls=np.flatnonzero(full)
    refs=[np.flatnonzero(full&d.style.eq(s).to_numpy()) for s in ("Blond","Pils/Lager")]
    labels=d.style.to_numpy();keys=list(TARGETS)
    rng=np.random.default_rng(26381)
    rows=[];loss=[]
    for scheme,splitter in [("random",KFold(5,shuffle=True,random_state=619)),("style_holdout",GroupKFold(5))]:
        gen=splitter.split(controls,groups=labels[controls]) if scheme=="style_holdout" else splitter.split(controls)
        for fold,(ai,bi) in enumerate(gen):
            a,b=controls[ai],controls[bi]
            za=axes(raw.iloc[a],raw.iloc[a]);zb=axes(raw.iloc[a],raw.iloc[b])
            for mode in ("constant","linear","additive","interaction","within_style_shuffle"):
                if mode=="constant":
                    yp=np.broadcast_to(y[a].mean(axis=0),(len(b),len(keys)))
                else:
                    zz=za.copy()
                    if mode=="within_style_shuffle":
                        for group in np.unique(labels[a]):
                            ix=np.where(labels[a]==group)[0]
                            zz[ix]=zz[rng.permutation(ix)]
                    model=fit_surface(zz,y[a],"interaction" if mode=="within_style_shuffle" else mode)
                    yp=predict(model,zb,"interaction" if mode=="within_style_shuffle" else mode)
                for j,field in enumerate(keys):
                    rows.append(pd.DataFrame({"beer":d.x.index[b],"scheme":scheme,"fold":fold,"model":mode,
                                              "field":field,"truth":y[b,j],"prediction":yp[:,j]}))
    cv=pd.concat(rows,ignore_index=True)
    cv["error"]=abs(cv.prediction-cv.truth)
    csv_save(cv,OUT/"q1_cv_products.csv")
    csv_save(cv.groupby(["scheme","model","field"],as_index=False).error.mean(),OUT/"q1_cv.csv")
    z=axes(raw.iloc[controls],raw)
    X,owners=terms(z,"interaction")
    loo=predict(fit_surface(z[controls],y[controls],"interaction"),z,"interaction")
    model=fit_surface(z[controls],y[controls],"interaction")
    ref_mean=lambda values: .5*(values[refs[0]].mean(axis=0)+values[refs[1]].mean(axis=0))
    effect=assign(model,X[low].mean(0)-ref_mean(X),owners)
    observed=y[low].mean(0)-ref_mean(y)
    delta=loo[low].mean(0)-ref_mean(loo)
    assert np.allclose(effect.sum(0),delta)
    draws=[]
    low_idx=np.where(low)[0]
    for _ in range(600):
        # Fixed training ECDF scale; refit response surface with style-stratified product bootstrap.
        training=np.concatenate([rng.choice(g,len(g),replace=True) for s in np.unique(labels[controls])
                                 if len(g:=controls[labels[controls]==s])])
        li=rng.choice(low_idx,len(low_idx),replace=True)
        r1,r2=(rng.choice(ids,len(ids),replace=True) for ids in refs)
        m=fit_surface(z[training],y[training],"interaction")
        draws.append(assign(m,X[li].mean(0)-.5*(X[r1].mean(0)+X[r2].mean(0)),owners))
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    ctable=pd.DataFrame([{"module":g,"field":k,"contribution":effect[i,j],"lo":lo[i,j],"hi":hi[i,j],
                          "observed_gap":observed[j],"fitted_gap":delta[j],"unexplained":observed[j]-delta[j]}
                        for i,g in enumerate(MODULES) for j,k in enumerate(keys)])
    csv_save(ctable,OUT/"q1_decomposition.csv")
    zfloor=axes(raw.iloc[controls],raw,hide_floor=True)
    m=fit_surface(zfloor[controls],y[controls],"interaction"); alt=predict(m,zfloor,"interaction")
    csv_save(pd.DataFrame({"field":keys,"observed":observed,"fitted":delta,"positive_only":alt[low].mean(0)-ref_mean(alt),
                           "target_mae":np.abs(loo[low]-y[low]).mean(0)}),OUT/"q1_gaps.csv")
    distance=cdist(z,z[controls])
    train_dist=distance[controls].copy();np.fill_diagonal(train_dist,np.inf)
    cut=np.quantile(train_dist.min(1),.95)
    frame=pd.DataFrame(z,columns=MODULES,index=d.x.index).join(d.y[list(TARGETS)].add_prefix("score_"))
    frame["style"]=labels;frame["low"]=low
    frame["full_reference"]=full;frame["nearest_distance"]=np.where(full,0.,distance.min(1))
    frame.loc[d.x.index[controls],"nearest_distance"]=train_dist.min(1)
    frame["support95"]=frame.nearest_distance<=cut
    for j,k in enumerate(keys):
        frame["fit_"+k]=loo[:,j]
    csv_save(frame.reset_index(),OUT/"q1_products.csv")
    mesh=np.stack(np.meshgrid(np.linspace(.02,.98,35),np.linspace(.02,.98,35)),axis=-1).reshape(-1,2)
    grid=np.repeat(np.median(z[controls],axis=0)[None,:],len(mesh),axis=0);grid[:,:2]=mesh
    boundary=Delaunay(z[controls,:2]).find_simplex(mesh)>=0
    surf=predict(model,grid,"interaction")
    csv_save(pd.DataFrame({"ethanol_percentile":mesh[:,0],"solids_percentile":mesh[:,1],"in_projected_hull":boundary,
                           "body":surf[:,0],"aftertaste":surf[:,1]}),OUT/"q1_surface.csv")
    external=pd.read_csv(ROOT/"inputs/evidence/followup_research_data.csv",encoding="latin1")
    ze=axes(external,external,external=True)
    ext_pred=predict(model,ze,"interaction")
    records=[];summaries=[]
    for j,(name,col) in enumerate(TARGETS.items()):
        if col is None: continue
        for idx,group in [(np.ones(len(external),dtype=bool),"all"),(external.low_non_alcohol.eq("NABLAB").to_numpy(),"NABLAB"),
                           (external.low_non_alcohol.eq("BEER").to_numpy(),"BEER")]:
            ok=idx&external[col].notna().to_numpy()
            pred=ext_pred[ok,j]; truth=external.loc[ok,col].to_numpy()
            rho=spearmanr(pred,truth).statistic
            rr=np.array([spearmanr(pred[ix],truth[ix]).statistic for ix in rng.integers(len(truth),size=(400,len(truth)))])
            summaries.append({"field":name,"external_field":col,"group":group,"n":int(ok.sum()),"rho":rho,
                              "lo":np.nanquantile(rr,.025),"hi":np.nanquantile(rr,.975)})
        records.append(pd.DataFrame({"sample":external["sample"],"style":external["style"],"group":external.low_non_alcohol,
                                     "field":name,"target_external_scale":external[col],"prediction_primary_scale":ext_pred[:,j]}))
    csv_save(pd.concat(records),OUT/"q1_external_products.csv")
    csv_save(pd.DataFrame(summaries),OUT/"q1_external_rank.csv")
    json_save(OUT/"q1_scope.json",{"eligible_full":len(controls),"low":int(low.sum()),"reference_counts":[len(r) for r in refs],
                 "low_outside_reference_distance95":int((~frame.loc[low,"support95"]).sum()),"distance95":float(cut),
                 "external_products":len(external),"scale":"within-cohort chemical percentiles / sensory rank only",
                 "max_decomposition_error":float(np.max(abs(effect.sum(0)-delta)))})
    print(pd.read_csv(OUT/"q1_gaps.csv").round(3).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=2): run()
