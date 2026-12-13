"""Separate CPU benchmarks. Only public checkpoints enter the pretrained adapters."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from common import ROOT, OUT, SCENARIOS, code, csv_save, load, mask_set, partitions, positions, rule_project


class CatRoute:
    def __init__(self,x,y,c,event,seed):
        from catboost import CatBoostClassifier, CatBoostRegressor
        common=dict(iterations=140,depth=4,learning_rate=.075,thread_count=3,random_seed=seed,
                    verbose=False,allow_writing_files=False,task_type="CPU",border_count=32)
        self.style=CatBoostClassifier(auto_class_weights="SqrtBalanced",**common).fit(x,c)
        self.risk=CatBoostClassifier(**common).fit(x,event.astype(int))
        self.pc=PCA(n_components=7).fit(y)
        self.sensory=CatBoostRegressor(loss_function="MultiRMSE",**common).fit(x,self.pc.transform(y))

    def predict(self,x):
        p=np.zeros((len(x),22)); p[:,self.style.classes_.astype(int)]=self.style.predict_proba(x)
        return p,self.pc.inverse_transform(self.sensory.predict(x)),self.risk.predict_proba(x)[:,1]


class NeuRoute:
    def __init__(self,x,y,c,event,seed,gate):
        import torch
        from torch import nn
        torch.manual_seed(seed); torch.set_num_threads(3)
        self.med=np.nanmedian(x,axis=0); self.scale=np.nanstd(x,axis=0).clip(.08)
        self.loc=y.mean(0); self.sy=y.std(0).clip(.02)
        train=torch.tensor(self.standard(x),dtype=torch.float32)
        truth=torch.tensor((y-self.loc)/self.sy,dtype=torch.float32)
        lab=torch.tensor(c,dtype=torch.long)
        risk=torch.tensor(event,dtype=torch.float32)
        weights=torch.tensor((np.bincount(c,minlength=22)+2.)**(-.4),dtype=torch.float32)
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.shift=nn.Parameter(torch.zeros(x.shape[1]))
                self.down=nn.Linear(x.shape[1],20,bias=False);self.up=nn.Linear(20,x.shape[1],bias=False)
                self.hidden=nn.Sequential(nn.Linear(x.shape[1]*2,72),nn.LayerNorm(72),nn.GELU(),nn.Dropout(.16))
                self.style=nn.Linear(72,22);self.scores=nn.Linear(72,40);self.risk=nn.Linear(72,1)
            def forward(self,x):
                obs=torch.isfinite(x)
                start=torch.where(obs,torch.nan_to_num(x)-self.shift,0.)
                h=start
                for _ in range(3):
                    update=self.up(self.down(h))
                    h=start+.6*(update*obs if gate else update)
                core=self.hidden(torch.cat([h,obs.float()-.65],dim=1))
                return self.style(core),self.scores(core),self.risk(core).flatten()
        self.net=Net()
        opt=torch.optim.AdamW(self.net.parameters(),lr=.0025,weight_decay=.035)
        for ep in range(92):
            self.net.train()
            cut=torch.rand((len(train),1))*.76
            augmented=train.masked_fill(torch.rand_like(train)<cut,float("nan"))
            style,sens,risk_out=self.net(augmented)
            loss=nn.functional.cross_entropy(style,lab,weight=weights)+.9*nn.functional.smooth_l1_loss(sens,truth)
            loss+=.50*nn.functional.binary_cross_entropy_with_logits(risk_out,risk)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),3);opt.step()
        self.net.eval()

    def standard(self,x):
        return np.clip((x-self.med)/self.scale,-4,4)

    def predict(self,x):
        import torch
        with torch.no_grad():
            style,sens,risk=self.net(torch.tensor(self.standard(x),dtype=torch.float32))
            return style.softmax(1).numpy(),sens.numpy()*self.sy+self.loc,risk.sigmoid().numpy()


class Foundation:
    def __init__(self,x,y,c,event,seed,route):
        import torch
        torch.set_num_threads(4)
        self.route=route
        # Fixed training-only panel for affordable CPU evaluation.
        z=np.nan_to_num((x-np.nanmedian(x,axis=0))/np.nanstd(x,axis=0).clip(.1)).clip(-4,4)
        self.fold_encoder=None
        if route in ("icl","icl_recover"):
            from tabicl import TabICLClassifier
            signals=[(z[c==k].mean(0)-z.mean(0))*np.sqrt((c==k).sum()/((c==k).sum()+3)) for k in np.unique(c)]
            self.cols=np.argsort(np.mean(np.square(signals),axis=0))[-48:]
            if route=="icl_recover":
                from models import RankChemistry
                self.fold_encoder=RankChemistry(x)
                x=self.fold_encoder.encode(x)
            self.model=TabICLClassifier(n_estimators=1,device="cpu",model_path=str(ROOT/"weights/tabicl-classifier-v2-20260212.ckpt"),
                                        random_state=seed,verbose=False,n_jobs=4,allow_auto_download=False).fit(x[:,self.cols],c)
        else:
            from tabpfn import TabPFNClassifier
            self.cols=np.argsort(np.abs(z.T@(event-event.mean())))[-48:]
            self.model=TabPFNClassifier(device="cpu",n_estimators=2,model_path=str(ROOT/"weights/tabpfn-v2-classifier.ckpt"),
                                        random_state=seed).fit(x[:,self.cols],event.astype(int))

    def predict(self,x):
        if self.fold_encoder is not None:
            x=self.fold_encoder.encode(x)
        p=self.model.predict_proba(x[:,self.cols])
        if self.route=="pfn":
            return None,None,p[:,1]
        q=np.zeros((len(x),22));q[:,self.model.classes_.astype(int)]=p
        return q,None,None


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("route",choices=("catboost","cat_aug","neumiss","ungated","icl","icl_recover","pfn"))
    ap.add_argument("--folds",default="0,1,2,9,10,11")
    ap.add_argument("--all-masks",action="store_true")
    ap.add_argument("--resume",action="store_true")
    a=ap.parse_args()
    d,X,Y,C,V=load()
    groups=d.meta.origin.fillna("unknown").to_numpy()
    directory=OUT/"frontier"/a.route; directory.mkdir(parents=True,exist_ok=True)
    for i,f in enumerate(partitions()):
        if i not in list(map(int,a.folds.split(","))):
            continue
        name=code(f)
        if a.resume and (directory/(name+".csv")).is_file():
            continue
        tick=perf_counter(); g=positions(d,f); dev,t=g["dev"],g["test"]
        args=(X[dev],Y[dev],C[dev],V[dev]>1.,f["seed"])
        if a.route=="cat_aug":
            rng=np.random.default_rng(f["seed"]+352)
            x,y,c,ev,seed=args
            augmented=[np.where(rng.random(x.shape)<r,np.nan,x) for r in (.30,.70)]
            model=CatRoute(np.vstack([x,*augmented]),np.tile(y,(3,1)),np.tile(c,3),np.tile(ev,3),seed)
        elif a.route=="catboost":
            model=CatRoute(*args)
        elif a.route in ("neumiss","ungated"):
            model=NeuRoute(*args,gate=a.route=="neumiss")
        else:
            model=Foundation(*args,route=a.route)
        sets=mask_set(X,t,dev,groups,f["seed"]+80)
        records=[];outputs={}
        for i,(m,r) in enumerate(SCENARIOS):
            if m!="mcar" and not a.all_masks:
                continue
            p,y,risk=model.predict(sets[m,r])
            row=pd.DataFrame({"beer":d.x.index[t],"repeat":f["repeat"],"fold":f["fold"],
                              "mechanism":m,"rate":r,"route":a.route,"class":C[t],"event":V[t]>1.})
            if p is not None:
                row["guess"]=p.argmax(1);row["confidence"]=p.max(1);row["p_true"]=p[np.arange(len(t)),C[t]]
                outputs[f"s{i}_style"]=p.astype("float32")
            if y is not None:
                y=rule_project(y,d.rules)
                row["mae"]=np.abs(y-Y[t]).mean(1); outputs[f"s{i}_sensory"]=y.astype("float32")
            if risk is not None:
                row["risk"]=risk;row["brier"]=(risk-(V[t]>1))**2
                outputs[f"s{i}_risk"]=risk.astype("float32")
            records.append(row)
        elapsed=perf_counter()-tick
        df=pd.concat(records,ignore_index=True);df["fold_seconds"]=elapsed
        outputs["beer"]=d.x.index[t].to_numpy()
        np.savez_compressed(directory/(name+".npz"),**outputs)
        csv_save(df,directory/(name+".csv"));print(a.route,name,round(elapsed,2),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
