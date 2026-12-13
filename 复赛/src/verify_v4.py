"""Independently aggregate V4 outcomes and check archived model and figure contracts."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score
from common import ROOT, SCENARIOS, load, partitions, positions, code, json_save
from measure_v4 import info
from visualization_review.apply_review import VIZ, apply, checked_path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_history():
    freeze=json.loads((ROOT/"evidence/frozen.json").read_text("utf-8"))
    old_dirs=("autonomous_solution","autonomous_solution_v2","autonomous_solution_v3")
    checked={}
    for label,name in zip(freeze,old_dirs,strict=True):
        folder=ROOT.with_name(name)
        if not folder.exists():
            continue
        manifest=folder/"DELIVERY_MANIFEST.json"
        m=freeze[label]
        assert digest(manifest)==m["manifest"]
        files=json.loads(manifest.read_text("utf-8-sig"))["deliverables"]
        assert len(files)==m["files"]
        for key,record in files.items():
            assert digest(folder/key)==record["sha256"],(label,key)
        archive,=folder.glob("*.zip")
        assert digest(archive)==m["archive"]
        checked[label]=len(files)
    official=ROOT.parent.parent/"2026年MathorCup大数据挑战赛-赛道A复赛"
    verified=0
    if official.is_dir():
        for item in (ROOT/"inputs/official").rglob("*"):
            if item.is_file():
                assert digest(item)==digest(official/item.relative_to(ROOT/"inputs/official"))
                verified+=1
    return checked,verified

def verify_aggregate():
    results=ROOT/"results"
    trials=pd.read_csv(results/"v4_trials.csv")
    summary=pd.read_csv(results/"v4_summary.csv")
    checked=0
    for line in summary.itertuples(index=False):
        flags=trials.repeat.lt(3) if line.partition=="paired" else trials.repeat.eq(3)
        x=trials[flags & trials.mechanism.eq(line.mechanism) & trials.rate.eq(line.rate)
                 & trials.task.eq(line.task) & trials.route.eq(line.route)]
        assert len(x)==line.n and x.beer.nunique()==250
        if line.task=="style":
            assert np.isclose(line.f1,f1_score(x["style"],x.guess,average="macro"))
            assert np.isclose(line.top5,x.top5.astype(float).mean())
        elif line.task=="region":
            assert (x.outer | ~x.inside).all()
            assert np.all((x.width>=0)&(x.width<=6))
            assert np.allclose([line.inside,line.outer,line.width],x[["inside","outer","width"]].astype(float).mean())
        else:
            x=x[x.threshold.eq(1.)]
            loss=((x.prob-x.event.astype(float))**2).mean()
            assert np.allclose([line.brier,line.ap],[loss,average_precision_score(x.event,x.prob)])
        checked+=1
    return trials,checked

def verify_budgets(data,X):
    results=ROOT/"results"
    rows=pd.read_csv(results/"v4_budget_products.csv")
    summary=pd.read_csv(results/"v4_budget_summary.csv")
    count=0
    for line in summary.itertuples(index=False):
        t=rows.repeat.lt(3) if line.partition=="paired" else rows.repeat.eq(3)
        x=rows[t & rows.budget.eq(line.budget) & rows.route.eq(line.route)]
        assert x.beer.nunique()==250
        actual=[f1_score(x["style"],x.guess,average="macro"),x.mae.mean(),x.brier.mean()]
        assert np.allclose(actual,[line.f1,line.mae,line.brier])
    with np.load(results/"v4_budget_masks.npz") as masks:
        for fold in partitions():
            test=positions(data,fold)["test"]
            visible=np.isfinite(X[test])
            for route in ("conditional_mi","v3_bound","fixed"):
                prev=None
                for budget in (17,34,68,112):
                    raw=masks[f"{code(fold)}_{route}_{budget}"]
                    mask=np.unpackbits(raw,axis=1,count=X.shape[1]).astype(bool)
                    assert (mask.sum(1)==budget).all()
                    assert (~mask | visible).all()
                    assert prev is None or (~prev|mask).all()
                    if budget==17:
                        assert np.array_equal(raw,masks[f"{code(fold)}_fixed_17"])
                    prev=mask
                    count+=1
    return count,len(rows),len(summary)

def verify_math():
    mix=np.array([.3,.7])
    assert info(np.zeros((1,2)),mix)[0]<1e-12
    moment=np.array([-.65,1.2])
    expected=-sum(p*quad(lambda z:norm.pdf(z)*logsumexp(np.log(mix)-.5*(moment[k]+z-moment)**2),
                         -12,12,epsabs=1e-11)[0] for k,p in enumerate(mix))-.5
    computed=info(moment[None,:],mix)[0]
    assert abs(expected-computed)<.001
    p=joblib.load(ROOT/"models/v4_r0_f0.joblib")
    model=p["region"]
    rad=model.r_ell*np.sqrt(model.var)
    from scipy.linalg import cho_solve
    cov=np.linalg.inv(cho_solve(model.factor,np.eye(40)))
    witnesses=model.r_ell*cov/np.sqrt(model.var)[None,:]
    assert np.allclose(np.diag(witnesses),rad)
    assert np.allclose((witnesses*cho_solve(model.factor,witnesses)).sum(0),model.r_ell**2)
    return abs(expected-computed)

def verify_visual():
    m=json.loads((VIZ/"manifest.json").read_text("utf-8"))
    q=m["figures"]
    files=0
    for f in q:
        checked_path({"path":f["data"]["file"],"sha256":f["data"]["sha256"]})
        for v in f["versions"].values():
            places={ext:checked_path(file) for ext,file in v["files"].items()}
            files+=len(places)
            with Image.open(places["png"]) as img:
                assert img.width>500 and min(img.info["dpi"])>299
                img.verify()
            assert ET.parse(places["svg"]).getroot().tag.endswith("svg")
            assert len(PdfReader(places["pdf"]).pages)==1
        if "B" in f["versions"]:
            assert json.loads((VIZ/f["quality"]).read_text("utf-8"))["passed"]
        else:
            assert f["retained_reason"]
    with TemporaryDirectory() as temp:
        d=Path(temp)
        base=apply(d/"rollback",rollback=True)
        assert all(x["variant"]=="A" for x in base.values())
        options={}
        for f in q:
            options[f["id"]]={"status":"pending","variant":None,"note":"","data_sha256":f["data"]["sha256"]}
        f=next(f for f in q if f["id"]=="v4_region")
        chosen=options[f["id"]]
        chosen.update(status="B",variant="B",files={k:v["sha256"] for k,v in f["versions"]["B"]["files"].items()})
        payload={"schema":1,"confirmed":True,"manifest_sha256":m["digest"],"figures":options}
        verdict=apply(d/"mix",payload)
        assert sum(x["variant"]=="B" for x in verdict.values())==1
        assert digest(d/"mix/v4_region.svg")==chosen["files"]["svg"]
        checks={"draft":payload|{"confirmed":False},"manifest":payload|{"manifest_sha256":"0"*64}}
        for name,bad in checks.items():
            try:apply(d/name,bad)
            except ValueError:assert not (d/name).exists()
            else:raise AssertionError(f"unexpected adoption {name}")
        chosen["files"]["svg"]="0"*64
        try:apply(d/"stale",payload)
        except ValueError:assert not (d/"stale").exists()
        else:raise AssertionError("unexpected adoption with wrong asset hash")
    return len(q),sum("B" in f["versions"] for f in q),files

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record",type=Path)
    args=ap.parse_args()
    d,X,Y,C,V=load()
    for f in partitions():
        positions(d,f)
    inputs=json.loads((ROOT/"inputs/BUNDLED_SHA256.json").read_text("utf-8"))
    assert all(digest(ROOT/"inputs"/p)==h for p,h in inputs.items())
    trials,sums=verify_aggregate()
    n_b,n_bp,n_bs=verify_budgets(d,X)
    n_fig,n_b_fig,n_assets=verify_visual()
    historical,official=verify_history()
    ref=ROOT/"results/v4_trials_r0_f0.csv"
    replay=None
    if ref.exists():
        x=pd.read_csv(ref)
        expected=trials[(trials.repeat==0)&(trials.fold==0)].reset_index(drop=True)
        pd.testing.assert_frame_equal(x,expected,check_exact=True)
        replay=len(x)
    qa={"independent_beers":len(X),"chemical_measurements":X.shape[1],"sensory_outputs":Y.shape[1],
        "outer_folds":len(partitions()),"mask_scenarios":len(SCENARIOS),"trial_rows":len(trials),
        "recomputed_main_summary_rows":sums,"budget_mask_arrays":n_b,"budget_product_rows":n_bp,
        "recomputed_budget_summary_rows":n_bs,"quadrature_7node_difference_nats":verify_math(),
        "regions_40d_projection_math":"PASS","replayed_trial_rows_exact":replay,
        "bundled_input_files":len(inputs),"official_local_source_matches":official,
        "frozen_manifest_files":historical,"figure_groups":n_fig,"optimized_candidates":n_b_fig,
        "verified_version_asset_links":n_assets,"unsigned_review_adoption":"DRAFT_AND_STALE_REJECTED",
        "automatic_scope":"research estimates and files, not independent new beer samples"}
    if args.record:
        json_save(args.record,qa)
    print(json.dumps(qa,ensure_ascii=False))

if __name__=="__main__":
    main()
