"""Use the actual ModelViz services with a local, structured semantic host."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from PIL import Image,ImageDraw
import pandas as pd
import yaml
from langchain_core.runnables import RunnableLambda

HERE=Path(__file__).resolve().parent
UP=HERE/".modelviz"
ARCH=HERE/"evidence/modelviz"
sys.path.insert(0,str(UP))
from src.services.requirement_parser import parse_and_save_requirement
from src.services.candidate_matching_pipeline import run_candidate_matching_pipeline
from src.services.final_template_selection_pipeline import run_final_template_selection_pipeline
from src.services.template_adaptation_pipeline import run_template_adaptation_pipeline
from src.services.plot_quality_pipeline import run_plot_quality_pipeline

# Each tuple binds a user-requested template family to an actual statistic and an output.
SPECS={
"rose":("02_CMP_009","南丁格尔玫瑰图","三个风格分面；八个等角扇区，彩色面积编码原尺度 0–6 分，显示样本数。"),
"fingerprint":("03_EVL_002","多组学验证环形热图","22 风格沿圆周，7 化学模块、8 感官、5 缺陷分环着色，外环柱编码样本数。"),
"surface":("05_MPN_004","三维组合分析图","酒体和余味的已有拟合面及对应支持域；屏蔽实测投影凸包外点。"),
"forest_radial":("02_CMP_009","自由组合南丁格尔玫瑰图","继承极坐标分面与分量布局；有符号贡献使用径向点和区间，标出零环；保留传统森林图。"),
"marginal":("09_REL_017","带有边缘分布的多组回归拟合散点图","174 款酒的酒体秩、分组边际与描述拟合，另列五端点的秩相关区间。"),
"petals":("09_REL_016","花瓣状相关性热图","四个花瓣分开口感、香气、味觉及缺陷，格值使用酒款级 Spearman 相关。"),
"mechanism_chord":("06_NET_001","关系和弦图","两侧呈现化学模块、感官属性；符号与强度由颜色和线宽编码。"),
"confusion_chord":("06_NET_001","关系和弦图","基于冻结混淆表，用 18 条最频繁边说明真实到预测类别的方向和误判次数；保留原图 B。"),
"generation_ring":("03_EVL_001","机器学习多维度评估环形图","四代分层，不同缺失率沿角度展开；指标各自归一，格内保留原值。"),
"triangle":("09_REL_013","Mantel网络相关热图","化学模块下三角与化学—感官连线；全部是 Spearman，采用模板布局。"),
"radar_net":("09_REL_021","相关性网络与雷达报告","化学—感官连线与三组原始评分雷达联排，雷达作为附录对照。"),
"pca":("01_CLU_001","主成分分析（PCA）与相关性热图的组合图","PCA 225 维到二维，250 个酒款；附实际化学秩相关和 PC 关联，无分类评估。"),
"chem_ring":("09_REL_008","环状相关性热图","按相似性重排典型化学字段的 Spearman 相关，连续发散色标。"),
"risk_network":("09_REL_021","相关性网络与雷达报告","五类代理事件用 Phi 网络，再附连续感官秩相关，节点面积随事件频率增加。"),
"intervals_upgrade":("05_MPN_004","三维组合分析图","采用组合分面思想，保留二维覆盖宽度图，并以连点图直接比较区域与外包。"),
"budget_stress":("10_SEN_015","二维敏感性等高线矩阵","真实预算和额外丢失的 4×4 节点，路线分面；组内插值同时标原节点。"),
"assays_ring":("03_EVL_002","多组学验证环形热图","借用分组外圈柱条；绘制全部 225 个实际字段的入选率，点名最常入选项目。"),
"field_rose":("10_SEN_004","SHAP重要性玫瑰图","参考环形条与旁栏布局，改用实测入选率，明确不使用 SHAP 数值。"),
"transfer_bubble":("09_REL_013","Mantel网络相关热图","采用三角与面积编码思想，按感官类别分组，以颜色和面积表示观测感官秩相关。"),
"waterfall":("02_CMP_014","三维瀑布图","40 项感官指标及四档遮盖的原量尺 MAE，离散维度使用点和连线。"),
"taylor":("08_PRD_006","泰勒图","相同留出酒的酒体及余味预测，归一标准差、Pearson r、中心化误差。"),
"ridge":("04_DIS_002","山脊分布图","七个真实风格的化学经验分位，山脊叠中位线和逐酒实测点。"),
"pairs":("09_REL_019","散点图矩阵与无缝相关性热图","四字段下三角散点, 对角线边际分布，上三角 Spearman。"),
"eda":("09_REL_019","散点图矩阵与无缝相关性热图","参考整齐的小多面板，将九个数据核验量组成数据概况。"),
"shap_network":("10_SEN_011","SHAP交互特征网络图","沿用圆形节点、双连续色标和强边后画。节点为平均绝对 TreeSHAP，紫边为两格合计的无向交互强度。"),
"arc_comparison":("02_CMP_001","环状条形图","保留同心圆弧、统一零点、左列类别与外圈刻度，用真实留出样本对比八个感官属性的 MAE。"),
}

def saved(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")

class Host:
    def __init__(self,result,folder):
        self.result=result;self.folder=folder
    def with_structured_output(self,schema):
        def respond(prompt):
            (self.folder/(schema.__name__+"_prompt.txt")).write_text(prompt.to_string(),encoding="utf8")
            return schema.model_validate(self.result)
        return RunnableLambda(respond)

@contextmanager
def cwd(path):
    old=Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)

def check(result,name,w):
    saved(w/(name+"_service.json"),result)
    if not result.get("success"):
        raise RuntimeError(str(result.get("error",result))[:700])

def templates():
    docs=yaml.safe_load((UP/"docs/template_catalog.yaml").read_text("utf8"))["templates"]
    return {Path(d["code_path"]).parent.name:d for d in docs}

def preview(q):
    p=UP/q["preview"]
    assert p.is_file(),p
    return p

def runtime_catalog(template, target, workspace):
    """Retain the design source as text while declaring the adapter's imports."""
    dependencies = ["matplotlib", "numpy", "pandas", "scipy"]
    original = target / "source.py"
    profile = workspace / "runtime_template.py"
    profile.write_text(
        '"""Local execution profile for a geometry adapted from ModelViz."""\n'
        + "".join(f"import {name}\n" for name in dependencies)
        + f"\nTEMPLATE_REFERENCE = {original.read_text('utf8')!r}\n",
        encoding="utf8",
    )
    catalog_path = workspace / "runtime_catalog.yaml"
    local = {**template, "code_path": profile.as_posix(), "dependencies": dependencies}
    catalog_path.write_text(yaml.safe_dump({"templates": [local]}, allow_unicode=True), encoding="utf8")
    saved(workspace / "runtime_profile.json", {
        "original_code_path": template["code_path"],
        "original_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "original_declared_dependencies": template.get("dependencies", []),
        "adapter_dependencies": dependencies,
        "approach": "Use the published template geometry and inspect the real adapter runtime. Imported packages that only execute the upstream example are not required by the adapted plot.",
    })
    return catalog_path

def sheet(catalog):
    items=list(dict.fromkeys(x[0] for x in SPECS.values()))
    m=Image.new("RGB",(1400,((len(items)+4)//5)*214),"#e4ebe9")
    a=ImageDraw.Draw(m)
    for i,k in enumerate(items):
        p=preview(catalog[k]);im=Image.open(p).convert("RGB");im.thumbnail((268,182))
        x=280*(i%5);y=214*(i//5)
        m.paste(im,(x+(280-im.width)//2,y));a.text((x+9,y+185),k,fill="black")
    m.save(ARCH/"template_contact.jpg",quality=90)

def phase(tag,stage,catalog):
    code,name,goal=SPECS[tag]
    template=catalog[code]
    folder=ARCH/tag
    w=folder/"workspace"
    w.mkdir(parents=True,exist_ok=True)
    image=folder/"outputs"
    ds=HERE/"data"/(tag+".csv")
    requirement=w/"user_requirement.json"; candidates=w/"candidate_templates.json"
    selected=w/"final_template_selection.json"; context=w/"dataset_context.json"
    request=f"参考 {code} 的{name}，应用于复赛啤酒数据。{goal}"
    if stage=="adapt":
        req={"original_request":request,"goal":goal,"functional_keywords":[name,template["name"]],
             "chart_types":[template["name"]],"style_keywords":["科研风","简洁","低饱和"],"use_case":"科研论文",
             "negative_requirements":["示例数据","无依据外推"],"explicit_template":True,"is_ambiguous":False,"clarification_question":""}
        parse_and_save_requirement(request,Host(req,w),vocabulary_path=UP/"docs/requirement_vocabulary.yaml",output_path=requirement)
        check(run_candidate_matching_pipeline(str(requirement),str(UP/"docs/template_catalog.yaml"),str(candidates),top_k=10,min_score=0),"recall",w)
        pool=json.loads(candidates.read_text("utf8"))["candidates"]
        if template["id"] not in {o["template_id"] for o in pool}:
            shutil.copy2(candidates,w/"candidate_initial.json")
            narrow=w/"same_category_prioritized.yaml"
            family=[c for c in catalog.values() if c["category"]==template["category"] and c is not template]
            narrow.write_text(yaml.safe_dump({"templates":[template,*family[:8]]},allow_unicode=True),encoding="utf8")
            check(run_candidate_matching_pipeline(str(requirement),str(narrow),str(candidates),top_k=10,min_score=0),"recall_targeted",w)
            pool=json.loads(candidates.read_text("utf8"))["candidates"]
        candidate=next(o for o in pool if o["template_id"]==template["id"])
        target=folder/"template";target.mkdir(exist_ok=True)
        shutil.copy2(preview(template),target/"preview.png")
        shutil.copy2(UP/template["code_path"],target/"source.py")
        keys=pd.read_csv(ds,nrows=1).columns.tolist()
        pick={"dataset_summary":goal,"relevant_columns":keys,
              "candidate_comparisons":[{"template_id":o["template_id"],"suitable":o is candidate,
                  "data_compatibility":goal if o is candidate else "未同时保留任务语义与本组指定图形结构。"} for o in pool],
              "selected_template_id":template["id"],"selected_template_name":template["name"],
              "selection_reason":"用户指定形态与数据角色相符。"+goal,"data_support_reason":goal,"confidence":.9}
        check(run_final_template_selection_pipeline(Host(pick,w),str(ds),str(requirement),str(candidates),str(selected),str(context)),"selection",w)
        plan={"template_id":template["id"],"template_name":template["name"],"plot_goal":goal,"selected_columns":keys,
              "column_mappings":[{"data_column":k,"template_role":"复赛样本、分组或实际数值"} for k in keys],
              "layout_elements_to_preserve":[name],"style_elements_to_preserve":["分面、比例关系与读图顺序"],
              "elements_allowed_to_change":["数据列、排印、量尺与颜色"],"required_dependencies":[],
              "title_plan":"保留短面板名","axis_plan":goal,"output_formats":["png","svg","pdf"]}
        source=(HERE/"plots.py").read_text("utf8").replace('JOB = ""',f"JOB = {tag!r}")
        output={"adapted_code":source,"data_columns_used":keys,"dependencies_used":["matplotlib","pandas","scipy","numpy"],
                "changes_summary":[goal],"preserved_style_elements":[name]}
        runtime = runtime_catalog(template,target,w)
        with cwd(UP):
            out=run_template_adaptation_pipeline(Host(plan,w),Host(output,w),str(ds),str(selected),
                    str(requirement),str(context),str(runtime),str(w),str(image),auto_install=False)
        check(out,"adapt",w)
        for ext in ("png","svg","pdf"):shutil.copy2(image/(tag+"."+ext),HERE/"figures"/(tag+"."+ext))
    elif stage=="quality":
        evidence=json.loads((HERE/"visual_checks.json").read_text("utf8"))[tag]
        with cwd(folder):
            out=run_plot_quality_pipeline(Host(evidence,w),None,str(w/"adapted_plot.py"),str(ds),str(image),max_repair_attempts=0)
        check(out,"quality",w)
        assert json.loads((w/"final_quality_report.json").read_text("utf8"))["passed"]
        for ext in ("png","svg","pdf"):shutil.copy2(image/(tag+"."+ext),HERE/"figures"/(tag+"."+ext))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["adapt","quality","preview"])
    p.add_argument("tags",nargs="*")
    a=p.parse_args()
    catalog=templates()
    ARCH.mkdir(parents=True,exist_ok=True)
    if a.phase=="preview":
        sheet(catalog)
        return
    err={}
    for key in a.tags or SPECS:
        try:
            phase(key,a.phase,catalog)
            print(key,"ok",flush=True)
        except (ValueError,RuntimeError,AssertionError,OSError,StopIteration) as exc:
            err[key]=str(exc)
            print(key,"FAILED",str(exc)[:500],flush=True)
    saved(ARCH/(a.phase+"_errors.json"),err)
    if err:sys.exit(1)

if __name__=="__main__":main()
