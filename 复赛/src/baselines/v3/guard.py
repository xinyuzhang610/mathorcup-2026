"""Cross-task shrinkage learned with an independent within-development guard."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from common import OUT, SCENARIOS, csv_save, load, mask_set, partitions, positions, rule_project
from models import RankChemistry, radial

class MultiResponse:
    def __init__(self,x,y,c,v):
        self.chem=RankChemistry(x);z=self.chem.encode(x);self.z=z
        T=np.column_stack([np.eye(22)[c],y,v>1.])
        self.center=T.mean(0);self.scale=T.std(0).clip(.15)
        t=(T-self.center)/self.scale
        signal=((z.T@t/len(t))**2).mean(1)
        self.w=.3+np.clip(signal/max(signal.mean(),.0001),0,5.)
        vals,U=np.linalg.eigh(radial(z,z,self.w,.75))
        corr=t.T@t/len(t)
        self.A=[]
        for B in (np.eye(len(corr)),.72*np.eye(len(corr))+.28*corr):
            b,Q=np.linalg.eigh(B)
            self.A.append(U@((U.T@t@Q)/(vals.clip(0)[:,None]+.66/b))@Q.T)
    def predict(self,x):
        K=radial(self.chem.encode(x),self.z,self.w,.75)
        return np.stack([(K@a)*self.scale+self.center for a in self.A])

def loss(T,labels,y,v):
    probs=softmax(T[:,:22]/.23,axis=1)
    f1=f1_score(labels,probs.argmax(1),labels=np.unique(labels),average="macro",zero_division=0)
    return np.r_[1-f1,abs(y-T[:,22:-1]).mean(0),np.mean(((v>1)-np.clip(T[:,-1],.005,.995))**2)]

def run():
    d,X,Y,C,V=load();groups=d.meta.origin.fillna("unknown").to_numpy()
    records=[];gate_rows=[]
    for f in partitions():
        g=positions(d,f);i,j,t=g["fit"],g["validation"],g["test"]
        fit=MultiResponse(X[i],Y[i],C[i],V[i])
        cases=mask_set(X,j,i,groups,f["seed"]+200); local=[]
        for (m,r),vx in cases.items():
            if m!="mcar":continue
            p,q=fit.predict(vx)
            local.append([loss((1-w)*p+w*q,C[j],Y[j],V[j]) for w in (0.,.25,.5,1.)])
        losses=np.mean(local,axis=0)
        # Absolute performance differences must justify additional coupling.
        penalty=np.r_[.012,np.repeat(.003,40),.002]
        grid=np.array([0.,.25,.5,1.])
        gate=grid[np.argmin(losses+grid[:,None]*penalty,axis=0)]
        gate_rows.extend({"repeat":f["repeat"],"fold":f["fold"],"target":name,"coupling":a}
                         for name,a in zip(["style",*d.y.columns,"risk"],gate,strict=True))
        w=np.r_[np.repeat(gate[0],22),gate[1:]]
        dev=g["dev"];model=MultiResponse(X[dev],Y[dev],C[dev],V[dev])
        cases=mask_set(X,t,dev,groups,f["seed"]+80)
        for m,r in SCENARIOS:
            p,q=model.predict(cases[(m,r)])
            for route,v in (("independent",p),("coupled",q),("gated",(1-w)*p+w*q)):
                yp=rule_project(v[:,22:-1],d.rules);pr=v[:,-1].clip(.005,.995)
                records.append(pd.DataFrame({"beer":d.x.index[t],"repeat":f["repeat"],"fold":f["fold"],"mechanism":m,
                            "rate":r,"route":route,"style":C[t],"guess":v[:,:22].argmax(1),"mae":abs(Y[t]-yp).mean(1),
                            "risk":pr,"event":V[t]>1,"brier":((V[t]>1)-pr)**2}))
    csv_save(pd.concat(records,ignore_index=True),OUT/"transfer_products.csv")
    csv_save(pd.DataFrame(gate_rows),OUT/"transfer_gates.csv")

if __name__=="__main__":
    with threadpool_limits(limits=2):run()
