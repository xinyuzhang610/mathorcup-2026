"""Assemble immutable per-figure evidence and same-data comparison inventory."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import pandas as pd
from catalogue import RECIPES,RETAIN
VIZ=Path(__file__).resolve().parent
ROOT=VIZ.parent
OLD=ROOT.with_name("autonomous_solution_v3")
UP=ROOT/".modelviz"
EXT=("png","svg","pdf")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def normal(path):
    return path.relative_to(VIZ).as_posix()
def save(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def clonefiles(source,out,name):
    out.mkdir(parents=True,exist_ok=True)
    for ext in EXT:shutil.copy2(source/(name+"."+ext),out/(name+"."+ext))
def original():
    from skill_driver import data_for
    for fid in RETAIN:data_for(fid)
    original_root=OLD/"figures"
    using_archive=not original_root.is_dir()
    if using_archive:
        original_root=VIZ/"originals"
    for p in sorted(original_root.glob("f*.*")):
        if p.suffix.lstrip(".") not in EXT+("drawio",):continue
        o=VIZ/"originals"/p.name;o.parent.mkdir(exist_ok=True)
        if not using_archive:shutil.copy2(p,o)
        if p.suffix.lstrip(".") in EXT:
            a=VIZ/"baseline"/p.name;a.parent.mkdir(exist_ok=True);shutil.copy2(o,a)
    for fid in (x for x in RECIPES if x.startswith("v4_")):
        b=VIZ/"baseline";b.mkdir(exist_ok=True)
        code=(VIZ/"plotting_scripts/figure_panels.py").read_text("utf-8").replace('FID = ""',f'FID = {fid!r}')
        append=VIZ/"plotting_scripts"/(fid+"_A.py");append.write_text(code,encoding="utf-8")
        out=VIZ/"skill_runs"/fid/"baseline_output"
        args=os.environ|{"DATA_PATH":str(VIZ/"source_data"/(fid+".csv")),"OUTPUT_DIR":str(out)}
        subprocess.run([sys.executable,"-B",str(append)],env=args,check=True)
        for ext in EXT:shutil.copy2(out/("figure."+ext),b/(fid+"."+ext))

def manifest():
    import yaml
    catalog={v["id"]:v for v in yaml.safe_load((UP/"docs/template_catalog.yaml").read_text(encoding="utf-8"))["templates"]}
    records=[]
    names=dict(pd.read_csv(ROOT/"reference/v3/figure_index.csv")[["figure","title"]].values)
    all_ids=sorted(set(names)|set(RECIPES))
    for f in ("optimized","quality_reports","decisions"):(VIZ/f).mkdir(exist_ok=True)
    for fid in all_ids:
        default={"title":names.get(fid),"chapter":{"f07_falsification":"Q1","f10_geometry":"Q2 风格","f11_frontier":"Q2 前沿"}.get(fid,"Q2 模型"),"detail":RETAIN.get(fid,"")}
        title,chapter,_,detail=RECIPES.get(fid,(default["title"],default["chapter"],"",default["detail"]))
        ds=VIZ/"source_data"/(fid+".csv")
        versions={}
        def item(folder,key,role,eligible):
            result={}
            for e in EXT:
                p=VIZ/folder/(fid+"."+e)
                result[e]={"path":normal(p),"sha256":digest(p)}
            versions[key]={"files":result,"role":role,"eligible":eligible}
        item("baseline","A","V3 同口径原图" if fid in names else "V4 普通基线",True)
        if fid in names:item("originals","V3","V3 历史原图",False)
        template=None;quality=None
        if fid not in RETAIN:
            job=VIZ/"skill_runs"/fid; ws=job/"workspace"
            selected=json.loads((ws/"final_template_selection.json").read_text("utf-8"))
            doc=catalog[selected["selected_template_id"]]
            target=job/"template";target.mkdir(exist_ok=True)
            shutil.copy2(UP/doc["preview"],target/"preview.png")
            shutil.copy2(UP/doc["code_path"],target/"original_template.py")
            for ext in EXT:shutil.copy2(job/"outputs"/("figure."+ext),VIZ/"optimized"/(fid+"."+ext))
            q=VIZ/"quality_reports"/(fid+".json")
            report=json.loads((ws/"final_quality_report.json").read_text("utf-8"))
            assert report["passed"],fid
            save(q,{k:v for k,v in report.items() if k not in ("final_outputs","final_script")})
            quality=normal(q)
            template={"id":selected["selected_template_id"],"name":doc["name"],"basis":selected["selection_reason"],
                         "preview":normal(target/"preview.png")}
            item("optimized","B","ModelViz 候选",True)
        records.append({"id":fid,"title":title,"chapter":chapter,"detail":detail,"data":{"file":normal(ds),"sha256":digest(ds)},
                        "versions":versions,"template":template,"quality":quality,"retained_reason":RETAIN.get(fid)})
    doc={"version":"V4.0","status":"AWAITING_HUMAN_REVIEW","figures":records,
         "upstream_commit":"cd9eac0202163706bbcef269c0c5623c79bb8eb5"}
    doc["digest"]=hashlib.sha256(json.dumps(doc,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    save(VIZ/"manifest.json",doc)
    (VIZ/"manifest.js").write_text("window.FIGURE_REVIEW = "+json.dumps(doc,ensure_ascii=False)+";\n",encoding="utf-8")
    print(len(records),sum("B"in r["versions"] for r in records),doc["digest"])
if __name__=="__main__":
    {"baseline":original,"manifest":manifest}[sys.argv[1]]()
