"""Local file handoff to the real ModelViz services. The host authors semantic decisions."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
from contextlib import contextmanager

import pandas as pd
from langchain_core.runnables import RunnableLambda

VIZ=Path(__file__).resolve().parent
ROOT=VIZ.parent
ORIGINAL=ROOT.with_name("autonomous_solution_v3")
UP=ROOT/".modelviz"
sys.path.insert(0,str(UP))
from catalogue import RECIPES, RETAIN
from src.services.requirement_parser import parse_and_save_requirement
from src.services.candidate_matching_pipeline import run_candidate_matching_pipeline
from src.services.final_template_selection_pipeline import run_final_template_selection_pipeline
from src.services.template_adaptation_pipeline import run_template_adaptation_pipeline
from src.services.plot_quality_pipeline import run_plot_quality_pipeline

def dump(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def read(path):
    return json.loads(path.read_text("utf-8"))
def passed(name,result,folder):
    dump(folder/(name+"_service_return.json"),result)
    if not result.get("success"):
        raise RuntimeError(f"{name}: "+str(result.get("error",result)))
class LocalHost:
    """Bridge a recorded host response to a schema, logging the real service prompt."""
    def __init__(self,response,folder):
        self.value=response;self.folder=folder
    def with_structured_output(self,schema):
        def call(prompt):
            (self.folder/(schema.__name__+"_prompt.txt")).write_text(prompt.to_string(),encoding="utf-8")
            return schema.model_validate(self.value)
        return RunnableLambda(call)

@contextmanager
def work(folder):
    old=Path.cwd()
    os.chdir(folder)
    try:yield
    finally:os.chdir(old)

def data_for(fid):
    p=VIZ/"source_data"/(fid+".csv")
    p.parent.mkdir(exist_ok=True)
    if fid.startswith("v4_"):
        s=ROOT/"results"/("v4_budget_summary.csv" if fid=="v4_value" else "v4_summary.csv")
        d=pd.read_csv(s)
        if fid!="v4_value":
            t={"v4_fusion":"style","v4_risk":"risk","v4_region":"region"}[fid]
            d=d[(d.mechanism=="mcar") & (d.task==t)]
        d.assign(panel="v4").to_csv(p,index=False,encoding="utf-8-sig")
    else:
        f=ORIGINAL/"figures/data"
        z=[]
        for path in sorted(f.glob(fid+"_*.csv")):
            q=pd.read_csv(path);q["panel"]=path.stem[len(fid)+1:];z.append(q)
        if not z and p.is_file():return p
        assert z
        pd.concat(z,ignore_index=True).to_csv(p,index=False,encoding="utf-8-sig")
    return p

def stage(fid,phase):
    title,group,kind,request=RECIPES[fid]
    folder=VIZ/"skill_runs"/fid
    workspace=folder/"workspace"; workspace.mkdir(parents=True,exist_ok=True)
    ds=VIZ/"source_data"/(fid+".csv")
    if phase=="recall":
        ds=data_for(fid)
        output=workspace/"user_requirement.json"
        model=LocalHost({"original_request":request,"goal":title,"functional_keywords":kind.split("与"),"chart_types":[kind],
                      "style_keywords":["科研风","简洁","低饱和"],"use_case":"科研论文",
                      "negative_requirements":["装饰性三维","重复大标题"],"is_ambiguous":False,"clarification_question":""},workspace)
        parse_and_save_requirement(request,model,vocabulary_path=UP/"docs/requirement_vocabulary.yaml",output_path=output)
        result=run_candidate_matching_pipeline(str(output),str(UP/"docs/template_catalog.yaml"),str(workspace/"candidate_templates.json"),top_k=10,min_score=0)
        passed("recall",result,workspace)
    elif phase=="adapt":
        host=read(VIZ/"host_selections.json")[fid]
        candidates=read(workspace/"candidate_templates.json")["candidates"]
        c=next((m for m in candidates if m["template_id"]==host["id"]),None)
        if c is None:raise ValueError((fid,host["id"],[x["template_id"] for x in candidates]))
        keys=[k for k in pd.read_csv(ds,nrows=3).columns if k!="panel"]+["panel"]
        decision={"dataset_summary":request,"relevant_columns":keys,
                  "candidate_comparisons":[{"template_id":o["template_id"],"suitable":o is c,
                    "data_compatibility":host["basis"] if o is c else "没有同时保留该图指定统计量与有效几何"}
                    for o in candidates],"selected_template_id":c["template_id"],"selected_template_name":c["template_name"],
                  "selection_reason":host["basis"],"data_support_reason":request,"confidence":.85}
        passed("selection",run_final_template_selection_pipeline(LocalHost(decision,workspace),str(ds),
              str(workspace/"user_requirement.json"),str(workspace/"candidate_templates.json"),str(workspace/"final_template_selection.json"),
              str(workspace/"dataset_context.json")),workspace)
        # Upstream loader expects template paths relative to its checkout. All writable outputs are per-figure absolute paths.
        p={"template_id":c["template_id"],"template_name":c["template_name"],"plot_goal":request,
           "selected_columns":keys,"column_mappings":[{"data_column":k,"template_role":"分面与量尺数值" if k!="panel" else "分面行角色"} for k in keys],
           "layout_elements_to_preserve":[host["basis"]],"style_elements_to_preserve":["多面板层级","统一坐标与字体"],
           "elements_allowed_to_change":["示例数据","坐标和图例映射"],"required_dependencies":[],
           "title_plan":"短面板名","axis_plan":"原口径","output_formats":["png","svg","pdf"]}
        code=(VIZ/"plotting_scripts/figure_panels.py").read_text("utf-8")
        code=code.replace('FID = ""',f'FID = {fid!r}').replace('MODE = "A"','MODE = "B"')
        with work(UP):
            result=run_template_adaptation_pipeline(LocalHost(p,workspace),
                LocalHost({"adapted_code":code,"data_columns_used":keys,"dependencies_used":["pandas","matplotlib"],
                           "changes_summary":[host["basis"]],"preserved_style_elements":[host["basis"]]},workspace),str(ds),
                str(workspace/"final_template_selection.json"),str(workspace/"user_requirement.json"),str(workspace/"dataset_context.json"),
                str(UP/"docs/template_catalog.yaml"),str(workspace),str(folder/"outputs"),auto_install=False)
        passed("adaptation",result,workspace)
    elif phase=="quality":
        visual=read(VIZ/"host_visual.json")[fid]
        with work(folder):
            result=run_plot_quality_pipeline(LocalHost(visual,workspace),None,str(workspace/"adapted_plot.py"),str(ds),
                                              str(folder/"outputs"),max_repair_attempts=0)
        passed("quality",result,workspace)

def main():
    a=argparse.ArgumentParser();a.add_argument("phase",choices=("recall","adapt","quality"))
    a.add_argument("--only",nargs="*");opts=a.parse_args()
    errors={}
    for fid in opts.only or RECIPES:
        try:
            stage(fid,opts.phase); print(fid,opts.phase,flush=True)
        except (RuntimeError,ValueError,FileNotFoundError) as e:
            errors[fid]=str(e);print(fid,str(e)[:520],flush=True)
    dump(VIZ/"skill_runs"/(opts.phase+"_errors.json"),errors)
    if errors:sys.exit(1)
if __name__=="__main__":main()
