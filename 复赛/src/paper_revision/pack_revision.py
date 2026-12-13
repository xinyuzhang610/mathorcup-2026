"""Package the reproducible figure inputs and editable manuscript sources."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from comparison_panels import TEMPLATES as COMPARISONS
from modelviz_run import SPECS, templates

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
PIN = "cd9eac0202163706bbcef269c0c5623c79bb8eb5"
REMOTE = f"https://github.com/hrdZhu/modelviz-skill/blob/{PIN}/"
REVISED = "MathorCup_A_V4_图表源码与复核.zip"

def package():
    metadata = yaml.safe_load((HERE/".modelviz/docs/template_catalog.yaml").read_text("utf8"))
    assert metadata["templates"]
    catalogue = templates()
    ledger = json.loads((HERE/"ledger.json").read_text("utf8"))
    qa = json.loads((HERE/"qa.json").read_text("utf8"))
    selected_dir = HERE/"selected_figures"
    selected = json.loads((selected_dir/"manifest.json").read_text("utf8"))
    rows = [
        "# 论文图表与 ModelViz 原始模板对照",
        "",
        f"ModelViz 版本 `{PIN}`。模板链接打开模型仓库中的原始 Python，文件所在目录同时提供参考图。",
        "",
        "| 图号 | 论文图名 | 模板与代码 | 本稿实现 | 输入 | 调整 |",
        "|---|---|---|---|---|---|",
    ]
    spec_rows = []
    for record in (x for x in ledger if x["kind"]=="figure"):
        tag = record["source"]
        if tag in selected:
            asset = selected[tag]
            codes = asset["templates"]
            implementation = f"selected_figures/{asset['script']}"
            note = asset["note"]
        elif tag in SPECS:
            code, _, note = SPECS[tag]
            codes, implementation = [code], "plots.py"
        elif tag in COMPARISONS:
            codes, note = COMPARISONS[tag]
            implementation = "comparison_panels.py"
        elif tag=="f09_failure":
            codes, implementation, note = [], "原 V4 图 9 B 版", "复核与原图像的 SHA-256 完全相同。"
        else:
            codes, implementation, note = [], "draw_flows.py", "使用可编辑矩形和虚线组框表述实际研究步骤。"
        links=[]
        for code in codes:
            item=catalogue[code]
            src=item["code_path"]
            links.append(f"[{code} {item['name']}]({REMOTE}{quote(src)})")
            spec_rows.append({"figure":tag,"code":code,"source":src,"preview":item["preview"],
                              "upstream_source_sha256":hashlib.sha256((HERE/".modelviz"/src).read_bytes()).hexdigest()})
        csv = f"data/{tag}.csv" if (HERE/"data"/f"{tag}.csv").is_file() else "—"
        if tag in selected:
            csv = ", ".join(f"selected_figures/{path}" for path in selected[tag]["inputs"])
        rows.append(f"| {record['number']} | {record['title']} | {', '.join(links) or '—'} | {implementation} | {csv} | {note.replace('|','∣')} |")
    (HERE/"MODEL_VIZ_MAPPING.md").write_text("\n".join(rows)+"\n","utf8")
    (HERE/"evidence/modelviz_sources.json").write_text(json.dumps(spec_rows,ensure_ascii=False,indent=2)+"\n","utf8")
    sources = (HERE/"build_revision.py").read_text("utf8").split("PAPER_CODE = [",1)[1].split("]",1)[0]
    import ast
    code = ast.literal_eval("["+sources+"]")
    with ZipFile(HERE/REVISED,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name in ("README.md","MODEL_VIZ_MAPPING.md","manuscript.md","appendix.md","ledger.json",
                     "tables.json","visual_checks.json","verify_revision.py","qa.json"):
            z.write(HERE/name,name)
        for name in code:
            path = Path(name)
            if path.parts[0]=="..":
                z.write((HERE/path).resolve(),str(Path("v4_source", *path.parts[1:])))
            else:
                z.write(HERE/path,name)
        for path in ("build.py","template_style.py","equations.xml","requirements-paper.txt"):
            z.write(V4/"paper"/path,"support/"+path)
        z.write(V4/"inputs/2026-官方论文模板.docx","support/official-template.docx")
        for folder in ("data","figures","selected_figures"):
            for path in sorted((HERE/folder).rglob("*")):
                if folder == "selected_figures" and path.suffix in {".py",".md",".json"}:
                    z.write(path,path.relative_to(HERE))
                if path.suffix in {".csv",".npz",".png",".svg",".pdf",".drawio"}:
                    z.write(path,path.relative_to(HERE))
        z.write(V4/"results/verification.json","evidence/v4_verification.json")
        z.write(HERE/"evidence/modelviz_sources.json","evidence/modelviz_sources.json")
        for tag in sorted(SPECS.keys() - selected.keys()):
            ws = HERE/"evidence/modelviz"/tag/"workspace"
            for file in ["adaptation_plan.json","final_template_selection.json","final_quality_report.json"]:
                z.write(ws/file,f"evidence/modelviz/{tag}/{file}")
    with ZipFile(HERE/REVISED) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        for tag, sha in qa["figure_png_sha256"].items():
            assert hashlib.sha256(z.read(f"figures/{tag}.png")).hexdigest()==sha
        z.extractall(HERE/"scratch/package_check")
        print(f"{len(z.namelist())} entries, {(HERE/REVISED).stat().st_size} bytes")

if __name__ == "__main__":
    package()
