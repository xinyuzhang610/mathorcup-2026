"""Save replayable challenged model weights and compare their predictions with archived fold zero."""
import json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,load,partitions,positions,rule_project
from frontier import CatRoute, NeuRoute
from threadpoolctl import threadpool_limits

def run():
    import torch
    from catboost import CatBoostClassifier,CatBoostRegressor
    d,X,Y,C,V=load();f=partitions()[0];g=positions(d,f);i,t=g["dev"],g["test"]
    directory=ROOT/"models/challengers";directory.mkdir(exist_ok=True)
    checked={}
    for route in ("catboost","cat_aug","neumiss","ungated"):
        out=directory/route;out.mkdir(exist_ok=True)
        x,y,c,event,seed=X[i],Y[i],C[i],V[i]>1.,f["seed"]
        if route=="cat_aug":
            rng=np.random.default_rng(seed+352)
            extra=[np.where(rng.random(x.shape)<r,np.nan,x) for r in (.30,.70)]
            x=np.vstack([x,*extra]);y=np.tile(y,(3,1));c=np.tile(c,3);event=np.tile(event,3)
        if route.startswith("cat"):
            mod=CatRoute(x,y,c,event,seed)
            for label,part in (("style",mod.style),("risk",mod.risk),("scores",mod.sensory)):
                part.save_model(str(out/(label+".cbm")))
            np.savez_compressed(out/"pca.npz",components=mod.pc.components_,mean=mod.pc.mean_)
            cc=CatBoostClassifier().load_model(str(out/"style.cbm"))
            p=np.zeros((len(t),22));p[:,cc.classes_.astype(int)]=cc.predict_proba(X[t])
            rr=CatBoostClassifier().load_model(str(out/"risk.cbm")).predict_proba(X[t])[:,1]
            yy=CatBoostRegressor().load_model(str(out/"scores.cbm")).predict(X[t])@mod.pc.components_+mod.pc.mean_
        else:
            mod=NeuRoute(x,y,c,event,seed,route=="neumiss")
            tensor=torch.tensor(mod.standard(X[t]),dtype=torch.float32)
            traced=torch.jit.trace(mod.net,tensor[:2]);traced.save(str(out/"network.pt"))
            np.savez_compressed(out/"scales.npz",center=mod.med,scale=mod.scale,y_center=mod.loc,y_scale=mod.sy)
            with torch.no_grad():
                a,b,k=torch.jit.load(str(out/"network.pt")).eval()(tensor)
                p,yy,rr=a.softmax(1).numpy(),b.numpy()*mod.sy+mod.loc,k.sigmoid().numpy()
        with np.load(OUT/"frontier"/route/"r0_f0.npz") as ref:
            for a,b in [(p,ref["s0_style"]),(rule_project(yy,d.rules),ref["s0_sensory"]),(rr,ref["s0_risk"])]:
                np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
        checked[route]=True
    (directory/"reloaded.json").write_text(json.dumps(checked,indent=2),encoding="utf-8")
if __name__=="__main__":
    with threadpool_limits(limits=3):run()
