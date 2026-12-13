"""Frozen-fold V4 style, risk and full-dimensional conformal region experiments."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logit, softmax
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, average_precision_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, RISK_FIELDS, SCENARIOS, THRESH, code, csv_save, load, mask_set, order_q, partitions, positions
from experiment import fold_model, soft_labels
from calibration import calibrated, fit_calibration

def style_signal(model, x):
    z=model.chem.encode(x)
    observed=np.isfinite(x).mean(1)
    return z,observed

class StyleHead:
    def __init__(self, model, labels):
        self.model=model
        self.train=model.train
        self.w=model.ws/model.ws.sum()
        self.labels=labels
        self.class_weight=(np.bincount(labels,minlength=22)+2.)**(-.55)
        g=self.kernel(self.train,self.train)
        self.svc=SVC(C=4.,kernel="precomputed",class_weight="balanced",decision_function_shape="ovr").fit(g,labels)
        self.sc=np.median(cdist(self.train*np.sqrt(self.w),self.train*np.sqrt(self.w),"sqeuclidean"))

    def kernel(self,a,b):
        dist=cdist(a*np.sqrt(self.w),b*np.sqrt(self.w),"sqeuclidean")
        return .58*np.exp(-dist/1.00)+.25*np.exp(-dist/.20)+.17*((a*self.w)@b.T)

    def predict(self,x,p):
        z, frac=style_signal(self.model,x)
        d=cdist(z*np.sqrt(self.w),self.train*np.sqrt(self.w),"sqeuclidean")
        nearest=np.partition(d,6,axis=1)[:,6]
        scale=np.maximum(nearest,.06)
        k=softmax(-3.1*d/scale[:,None],axis=1)
        q=(k@np.eye(22)[self.labels])*self.class_weight
        q=(q+.001)/(q+.001).sum(1,keepdims=True)
        other=np.full((len(x),22),-24.)
        other[:,self.svc.classes_]=self.svc.decision_function(self.kernel(z,self.train))
        q2=softmax(other/.80,axis=1)
        fav=np.max(q,axis=1)
        w=np.clip(.12+.48*frac*(fav-.17)/.35,.10,.50)[:,None]
        # Poor local class concentration reduces borrowing from the neighbourhood.
        blend=(1-w)*p+w*(.58*q+.42*q2)
        return {"v3_head":p,"neighbours":q,"multiscale":q2,"conditional_fusion":blend}, nearest

def spread_score(model,x):
    z=model.chem.encode(x)
    density=cdist(z*np.sqrt(model.wy/model.wy.sum()),model.train*np.sqrt(model.wy/model.wy.sum()),"sqeuclidean")
    return .12+.9*np.sqrt(np.partition(density,9,axis=1)[:,9])

class RiskHead:
    def __init__(self,model, bootstrap, counts):
        self.model=model
        K=model.K
        hard=model.hard
        mean=hard.mean(0)
        reliability=np.abs(bootstrap-.5)*2
        self.targets={}
        # Labels with unstable within-beer bootstrap ranks borrow evidence from the repeated panel.
        for mode in ("exchangeable_panel","hard_kernel","uniform_soft"):
            alpha=.65*(1-reliability) if mode=="exchangeable_panel" else 0. if mode=="hard_kernel" else .45
            y=(1-alpha)*hard+alpha*bootstrap
            weight=np.sqrt(counts/np.median(counts)).clip(.7,1.3) if mode=="exchangeable_panel" else np.ones(len(counts))
            cf=cho_factor(K+np.diag(1.20/weight))
            self.targets[mode]=cho_solve(cf,y-mean)
        self.center=mean

    def predict(self,x,prior):
        z=self.model.chem.encode(x)
        K=self.model.target_kernel(z,self.model.train)
        risks={k:(.65*(self.center+K@v)+.35*prior).clip(.005,.995) for k,v in self.targets.items()}
        return risks|{"v3_calibrated":prior}

class Region:
    """Intersection of a coordinate box and a shrinkage ellipsoid in standardized coordinates."""
    def __init__(self,model):
        self.sd=np.std(model.residual,axis=0).clip(.13)
        cov=LedoitWolf().fit(model.residual/self.sd).covariance_
        self.factor=cho_factor(cov)
        self.var=np.diag(cov)
        residual=model.residual/self.sd
        self.r_box=np.quantile(abs(residual).max(1),.86)
        self.r_ell=np.quantile(np.sqrt((residual*cho_solve(self.factor,residual.T).T).sum(1)),.86)

    def scores(self,y,p,s):
        z=(y-p)/(s[:,None]*self.sd)
        peak=np.abs(z).max(1)/self.r_box
        quad=np.sqrt(np.maximum(0,(z*cho_solve(self.factor,z.T).T).sum(1)))/self.r_ell
        return peak,quad

    def width(self,p,s,q,combo=True):
        diag=self.r_box if not combo else np.minimum(self.r_box,self.r_ell*np.sqrt(self.var))
        radius=(q*s)[:,None]*self.sd*diag
        return (np.clip(p-radius,0,6),np.clip(p+radius,0,6))

def scenario_scores(model, style, risk, region, x, p, choice):
    point=p["sensory"][choice["sensory"]]
    h,dist=style.predict(x,p["style"][choice["style"]])
    return point,h,dist,risk.predict(x,p["risk"]["risk_pool"]),spread_score(model,x)

def style_pick(style, pred, labels):
    # Keep one precomputed V3 route if an alternate has no internal evidence of advantage.
    z={}
    for name,val in pred.items():
        prob=val[np.arange(len(labels)),labels]
        correct=(val.argmax(1)==labels).astype(float)
        scale=(np.bincount(labels,minlength=22)[labels]+3.)**(-.50)
        z[name]=np.average(correct+.035*np.log(prob.clip(.001)),weights=scale)
    winner=max(z,key=z.get)
    return winner if z[winner]-z["v3_head"]>.012 else "v3_head"

def run(only=None, save_example=False):
    data,X,Y,C,V=load()
    names=data.meta.origin.fillna("unknown").to_numpy()
    soft=soft_labels(data)
    rows=[]; settings=[]; boot=[]
    for f in partitions():
        if only and code(f)!=only:continue
        g=positions(data,f);i,c,t=g["dev"],g["calibration"],g["test"];seed=f["seed"]
        model,choice,_,anchors,dec=fold_model(data,X,Y,C,soft,g,seed)
        local=StyleHead(model,C[i]); risk=RiskHead(model,soft[i],data.counts.to_numpy()[i]); region=Region(model)
        cal=mask_set(X,c,i,names,seed+70); test=mask_set(X,t,i,names,seed+80)
        from models import DecisionLaw
        j,v=g["fit"],g["validation"]
        warm=DecisionLaw(X[j],Y[j],C[j],soft[j],names,model.risk_idx,data.rules,seed)
        initial=StyleHead(warm,C[j]);vm=mask_set(X,v,j,names,seed+200)
        chosen={}
        for rate in (0.,.3,.5,.7):
            xx=vm["mcar",rate]
            heads,_=initial.predict(xx,warm.predict(xx)["style"][choice["style"]])
            chosen[rate]=style_pick(initial,heads,C[v])
        params={}
        risk_parameters={}
        for m,r in SCENARIOS:
            mca=model.predict(cal[m,r]); mts=model.predict(test[m,r])
            cp,cs,cd,cr,cz=scenario_scores(model,local,risk,region,cal[m,r],mca,choice)
            p,ls,dt,rs,sz=scenario_scores(model,local,risk,region,test[m,r],mts,choice)
            peak,quad=region.scores(Y[c],cp,cz); pk,qu=region.scores(Y[t],p,sz)
            scores=[("box",peak,pk,.9,False),("intersection",np.maximum(peak,quad),np.maximum(pk,qu),.9,True),
                    ("energy_correlated",quad,qu,.9,True)]
            base=pd.DataFrame({"beer":data.x.index[t],"repeat":f["repeat"],"fold":f["fold"],"rate":r,"mechanism":m,
                               "style":C[t],"event":V[t]>1.,"severity":V[t],"visible":np.isfinite(test[m,r]).sum(1),"distance":dt})
            for route,ss in (ls|{"selected":ls[chosen[r]]}).items():
                rows.append(base.assign(task="style",route=route,guess=ss.argmax(1),top5=(np.argsort(-ss,axis=1)[:,:5]==C[t,None]).any(1)))
            for route,p0 in rs.items():
                calib=fit_calibration(cr[route],V[c],model.prior)
                risk_parameters[m,r,route]=calib
                w=calibrated(p0,calib)
                for k,th in enumerate(THRESH):
                    y=V[t]>th
                    rows.append(base.assign(task="risk",route=route,threshold=th,event=y,prob=w[:,k],brier=(w[:,k]-y)**2))
            for route,s,st,conf,mix in scores:
                q=order_q(s,conf);qq=np.full(len(t),q)
                l,h=region.width(p,sz,qq,mix) if route!="energy_correlated" else (
                    (p-qq[:,None]*sz[:,None]*region.sd*region.r_ell*np.sqrt(region.var)).clip(0,6),
                    (p+qq[:,None]*sz[:,None]*region.sd*region.r_ell*np.sqrt(region.var)).clip(0,6))
                inside=((Y[t]>=l)&(Y[t]<=h)).all(1)
                assert np.all(inside | (st>q+1e-8))
                rows.append(base.assign(task="region",route=route,inside=st<=q+1e-8,outer=inside,width=(h-l).mean(1),
                                       span_body=(h-l)[:,data.y.columns.get_loc("body")]))
                params[m,r,route]=q
            settings.append({"repeat":f["repeat"],"fold":f["fold"],"rate":r,"mechanism":m,"chosen":chosen[r],
                            "validation_n":len(v)})
        if f["repeat"]==f["fold"]==0 and (not only or save_example):
            reserve=ROOT/"models/v4_r0_f0.joblib"
            joblib.dump({"local":local,"risk":risk,"region":region,"choices":chosen,"q":params,
                         "reference_choice":choice,"risk_calibration":risk_parameters,
                         "fields":data.x.columns.tolist(),"attributes":data.y.columns.tolist(),
                         "classes":data.class_names},reserve,compress=3)
        print(code(f),flush=True)
    suffix=("_"+only) if only else ""
    df=pd.concat(rows,ignore_index=True)
    csv_save(df,OUT/("v4_trials"+suffix+".csv"))
    csv_save(pd.DataFrame(settings),OUT/("v4_selection"+suffix+".csv"))
    calc=[]
    for part,g in (("paired",df[df.repeat<3]),("alternate",df[df.repeat==3])):
        for (m,r,t,n),j in g.groupby(["mechanism","rate","task","route"]):
            row={"partition":part,"mechanism":m,"rate":r,"task":t,"route":n,"n":len(j)}
            if t=="style":
                row|={"f1":f1_score(j["style"],j.guess.astype(int),average="macro"),"top5":j.top5.astype(float).mean()}
            if t=="region":
                row|={"inside":j.inside.astype(float).mean(),"outer":j.outer.astype(float).mean(),"width":j.width.mean()}
            if t=="risk":
                j=j[j.threshold==1.]
                row|={"brier":j.brier.mean(),"ap":average_precision_score(j.event.astype(int),j.prob)}
            calc.append(row)
    csv_save(pd.DataFrame(calc),OUT/("v4_summary"+suffix+".csv"))

if __name__=="__main__":
    from research import run as execute
    p=argparse.ArgumentParser();p.add_argument("--fold")
    p.add_argument("--save-example",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=2):execute(a.fold,a.save_example)
