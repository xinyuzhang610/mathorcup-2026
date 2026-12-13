"""Build the revised manuscript with the official page template and native Word fields."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
SUPPORT = HERE / "support" if (HERE / "support" / "template_style.py").is_file() else V4 / "paper"
sys.path.insert(0, str(SUPPORT))
from build import BIB, add_table, center
from template_style import REFERENCE_HASH, TEMPLATE, element, field, set_styles, setup_section, typography

STEM = "MathorCup_A_复赛论文终稿30页版"
TEAM_NUMBER = "MCB2603302"
TRACK = "（A）"
FIGURES = {
    "f01_framework": ("1", "研究总体框架", 15.85),
    "data_flow": ("3-1", "数据审计与模型输入", 15.4),
    "eda": ("3-2", "样本、化学输入和品评的数据概况", 15.9),
    "fold_flow": ("3-3", "模型拟合、校准与留出检验的分区流程", 15.4),
    "rose": ("2", "低醇、Blond 和 Pils/Lager 的感官玫瑰图", 15.8),
    "fingerprint": ("3", "22 类啤酒的化学和感官指纹", 15.6),
    "surface": ("4", "酒体和余味的拟合响应及样本支持域", 15.8),
    "f05_forest": ("5", "低醇风味差值的化学模块分解", 11.8),
    "marginal": ("6", "跨研究感官排序及 174 款酒的酒体边际分布", 16.0),
    "f07_falsification": ("7", "风格混杂与低醇留组检验", 15.5),
    "petals": ("4-1", "化学模块与四组感官属性的秩相关", 14.1),
    "shap_network": ("4-2", "酒体与余味回归的化学特征 SHAP 交互网络", 16),
    "generation_ring": ("8", "历史基线和候选路线的同折评价", 15.5),
    "f09_failure": ("9", "70% 随机缺失下的风格混淆与罕见类表现", 15.9),
    "triangle": ("10", "化学模块内相关及其与代表感官属性的关联", 15.9),
    "arc_comparison": ("5-1", "八项感官指标的留出 MAE 环状条形对比（单位为分）", 15.9),
    "risk_network": ("11", "五类缺陷代理事件的依赖及感官关联", 15.5),
    "intervals_upgrade": ("12", "联合区域命中与坐标外包宽度", 15.6),
    "f11_frontier": ("13", "预训练模型和缺失门控的留出对照", 15.7),
    "budget_stress": ("14", "检测预算与选测后丢失的留出敏感性", 15.9),
    "assays_ring": ("15", "68 项预算下各化学字段的入选率", 15.2),
    "transfer_bubble": ("16", "感官属性的分组秩相关", 14.3),
    "mechanism_chord": ("A-1", "化学模块与感官属性的秩相关弦图", 14),
    "chem_ring": ("A-2", "代表化学字段的分组秩相关环图", 14),
    "ridge": ("A-3", "七种风格的代表化学字段分布", 15.4),
    "radar_net": ("A-4", "化学与感官相关网络及风格雷达对照", 15.9),
    "pairs": ("A-5", "四项代表化学字段的散点矩阵", 14.7),
    "pca": ("B-1", "250 款酒的化学主成分投影与字段关联", 15.8),
    "confusion_chord": ("B-2", "70% 随机缺失下的主要误判流向", 14.4),
    "f10_geometry": ("B-3", "化学恢复消融与不同遮盖机制下的风格判别", 15.8),
    "waterfall": ("C-1", "四种遮盖水平下的 40 项感官绝对误差", 15.6),
    "taylor": ("C-2", "酒体与余味留出预测的泰勒图", 15.6),
    "f14_risk": ("D-1", "代理缺陷的校准与子组误差", 15.6),
    "f12_budget": ("D-2", "相同预测器下的不同检测预算与选测顺序", 15.6),
    "field_rose": ("D-3", "68 项预算下常选字段的入选率与名次", 15.6),
    "forest_radial": ("E-1", "酒体与余味的环形贡献对照", 15.6),
    "v4_fusion": ("F-1", "条件融合对风格判别的留出表现", 15.6),
    "v4_risk": ("F-2", "面板重抽、概率校准与代理风险", 15.6),
    "v4_region": ("F-3", "四十维区域几何的命中与外包宽度", 15.6),
    "v4_value": ("F-4", "条件信息上界和混合积分的实测比较", 15.6),
}
REFERENCES = BIB + [
    "Zhu H, ModelViz-Skill contributors，ModelViz-Skill，https://github.com/hrdZhu/modelviz-skill/tree/cd9eac0202163706bbcef269c0c5623c79bb8eb5，2026 年 12 月 5 日访问。",
    "MathorCup 数学应用挑战赛组委会，2026 年 MathorCup 大数据竞赛论文格式及提交规范，https://m.saikr.com/contest/notice_detail/49567，2026 年 12 月 5 日访问。",
    "Lundberg S M, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2:56–67, 2020. DOI 10.1038/s42256-019-0138-9.",
]
PAPER_CODE = [
    "../v1src/data.py", "../v1src/models.py", "../v1src/diagnosis.py",
    "../v1src/warning.py", "../v1src/score.py", "../common.py", "../mechanism.py",
    "../v2models.py", "../models.py", "../defects.py", "../calibration.py",
    "../acquisition.py", "../experiment.py", "../frontier.py", "../hybrid.py",
    "../analyze.py", "../research.py", "../measure_v4.py", "../diagnostics_v4.py",
    "../predict.py", "../predict_research.py", "../verify_v4.py",
    "../paper_revision/prepare.py", "../paper_revision/budget_stress.py",
    "../paper_revision/shap_interactions.py", "../paper_revision/plots.py",
    "../paper_revision/comparison_panels.py", "../paper_revision/draw_flows.py",
    "../paper_revision/modelviz_run.py", "../paper_revision/selected_figures/figure5/plot_figure5.py",
    "../paper_revision/selected_figures/figure6/prepare_data.py",
    "../paper_revision/selected_figures/figure6/plot_figure6.py",
    "organize_evidence.py", "build_revision.py", "render.ps1",
]
REFERENCE = re.compile(r"\[(\d+)\]")
POINTER = re.compile(r"\{\{(fig|table|eq|sec):([\w.]+)\}\}")

def setup_styles(doc):
    set_styles(doc)
    normal = doc.styles["Normal"].paragraph_format
    normal.line_spacing = 1.25
    normal.space_after = Pt(4.5)
    for num in range(1, 4):
        name = f"TOC {num}"
        style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH, builtin=True)
        typography(style, "Times New Roman", "宋体", 9.5, num == 1)
        f = style.paragraph_format
        f.first_line_indent = Pt(0)
        f.left_indent = Cm(.45 * (num - 1))
        f.space_after = Pt(0)
        f.space_before = Pt(0)
        f.line_spacing = Pt(13.5)
        f.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT, 1)
    for num in (2, 3):
        style = doc.styles.add_style(f"Supplement Heading {num}", WD_STYLE_TYPE.PARAGRAPH)
        typography(style, "Times New Roman", "黑体", 12 if num == 2 else 10.5, True)
        f = style.paragraph_format
        f.first_line_indent = Pt(0)
        f.space_before, f.space_after = Pt(10), Pt(5)
        f.keep_with_next = True
    mono = doc.styles.add_style("Source Listing", WD_STYLE_TYPE.PARAGRAPH)
    typography(mono, "Consolas", "等线", 7.6)
    f = mono.paragraph_format
    f.first_line_indent = Pt(0)
    f.line_spacing = Pt(10.2)
    f.space_after = Pt(0)
    f.widow_control = False

def anchor(paragraph, name, number):
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:name"), name)
    start.set(qn("w:id"), str(number))
    end.set(qn("w:id"), str(number))
    paragraph._p.insert(1 if paragraph._p.pPr is not None else 0, start)
    paragraph._p.append(end)

def add_text(doc, line, pointers):
    paragraph = doc.add_paragraph()
    position = 0
    for match in POINTER.finditer(line):
        paragraph.add_run(line[position:match.start()])
        target = pointers[match.group(1, 2)]
        link = OxmlElement("w:hyperlink")
        link.set(qn("w:anchor"), target["anchor"])
        run = paragraph.add_run(target["text"])
        link.append(run._r)
        paragraph._p.append(link)
        position = match.end()
    paragraph.add_run(line[position:])

def section_key(title):
    return re.match(r"^(?:附录 )?([A-F](?:\.\d+)*|\d+(?:\.\d+)*)\s", title).group(1)

def number_content(lines, sheets, math):
    counts, entries, ledger = Counter(), {}, []
    area = "main"
    for line in lines:
        if line.startswith("## 附录 "):
            area = section_key(line[3:])
        if line.startswith(("## ","### ","#### ")):
            title = line.split(" ",1)[1]
            key = section_key(title)
            kind, number = "sec", key
            label = (f"附录 {key}" if len(key)==1 and key.isalpha()
                     else f"{key} 节" if key[0].isalpha() else
                     f"第 {key} 节" if "." in key else f"第 {key} 章")
        elif line == "@code":
            kind, key, number, label = "sec", "F", "F", "附录 F"
        elif line.startswith(("@fig ","@table ","@eq ")):
            kind, key = line[1:].split()
            if kind == "eq":
                assert key in math, key
                counts[kind] += 1
                number = counts[kind]
                title, label = "", f"式（{number}）"
            else:
                counts[kind,area] += 1
                number = str(counts[kind,area])
                if area != "main":
                    number = f"{area}-{number}"
                title = FIGURES[key][1] if kind=="fig" else sheets[key]["title"]
                label = f"{'图' if kind=='fig' else '表'} {number}"
        else:
            continue
        assert (kind,key) not in entries, (kind,key)
        item = {"number":number, "anchor":f"{kind}_{key.replace('.', '_')}",
                "text":label, "id":len(entries)+1}
        entries[kind,key] = item
        if kind != "sec":
            record = {"kind":{"fig":"figure","table":"table","eq":"equation"}[kind],
                      "number":number,"source":key,"area":area, "anchor":item["anchor"]}
            if title:
                record["title"] = title
            ledger.append(record)
    assert {k for kind,k in entries if kind=="fig"} == set(FIGURES)
    assert {k for kind,k in entries if kind=="table"} == set(sheets)
    assert {k for kind,k in entries if kind=="eq"} == set(math)
    return entries, ledger

def add_formula(doc, math, number):
    p = doc.add_paragraph(style="PaperEquation")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    f = p.paragraph_format
    f.keep_together = True
    f.tab_stops.add_tab_stop(Cm(8), WD_TAB_ALIGNMENT.CENTER)
    f.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    p._p.append(deepcopy(math))
    p.add_run(f"\t({number})")
    return p

def source_appendix(doc, entry):
    doc.add_page_break()
    anchor(doc.add_heading("附录 F 计算源程序", level=1),entry["anchor"],entry["id"])
    doc.add_paragraph(
        "下列清单收录关键计算、复赛图表与成稿脚本。交付包中的 UTF-8 原文件另外提供，"
        "便于直接检索和运行。模型训练的其他入口、依赖版本、冻结划分与样本级预测随原 V4 包保留。"
    )
    doc.add_paragraph(
        "计算使用 Python 3.12.13、NumPy 2.5.4、pandas 3.1.0、SciPy 1.18.1 和 scikit-learn 1.9.1。"
        "树模型交互值使用 XGBoost 3.4.1。绘图环境使用 Matplotlib 3.11.2、NumPy 2.5.5 和 pandas 3.1.2。流程图经 Draw.io 和 "
        "Poppler 导出，Word 16.0.20625.20142 更新目录并排印。复算及重绘命令见下。终稿直接嵌入已存的图件。"
    )
    doc.add_paragraph("在 V4 根目录运行", "Supplement Heading 2")
    doc.add_paragraph("\n".join([
        "python -B mechanism.py", "python -B research.py", "python -B measure_v4.py",
        "python -B diagnostics_v4.py", "python -B verify_v4.py",
    ]), "Source Listing")
    doc.add_paragraph("历史绘图复现命令，在 paper_revision 目录运行", "Supplement Heading 2")
    doc.add_paragraph("\n".join([
        "python -B prepare.py", "python -B budget_stress.py", "python -B shap_interactions.py",
        "../.viz-env/Scripts/python.exe -B draw_flows.py",
        "../.viz-env/Scripts/python.exe -B modelviz_run.py adapt",
        "../.viz-env/Scripts/python.exe -B comparison_panels.py",
        "../.viz-env/Scripts/python.exe -B modelviz_run.py quality",
    ]), "Source Listing")
    doc.add_paragraph("终稿编排命令，在 paper_final_30p 目录运行", "Supplement Heading 2")
    doc.add_paragraph(f"python -B organize_evidence.py\npython -B build_revision.py\n./render.ps1 -Stem '{STEM}'", "Source Listing")
    for path in PAPER_CODE:
        path = Path(path)
        src = (HERE / path).resolve()
        if not src.is_file() and str(path).startswith(".."):
            src = HERE / "v4_source" / Path(*path.parts[1:])
        doc.add_paragraph("/".join(path.parts[1:]) if path.parts[0] == ".." else path.name, "Supplement Heading 2")
        rows = src.read_text(encoding="utf-8-sig").rstrip().splitlines()
        for i in range(0, len(rows), 18):
            doc.add_paragraph("\n".join(rows[i:i + 18]), "Source Listing")

def add_figure(doc, key, number):
    _, label, width = FIGURES[key]
    p = center(doc.add_paragraph())
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(HERE / "figures" / f"{key}.png"), width=Cm(width))
    return center(doc.add_paragraph(f"图 {number}　{label}", "PaperCaption"))

def main():
    official = SUPPORT / "official-template.docx"
    if not official.is_file():
        official = TEMPLATE
    assert hashlib.sha256(official.read_bytes()).hexdigest() == REFERENCE_HASH
    doc = Document(official)
    cover = doc.tables[0]
    assert [row.cells[0].text for row in cover.rows] == ["队伍编号", "赛道"]
    for row, value in zip(cover.rows, (TEAM_NUMBER, TRACK), strict=True):
        p = row.cells[1].paragraphs[0]
        p.runs[0].text = value
        for run in p.runs[1:]:
            run.text = ""
    for child in list(doc._element.body):
        if child != cover._tbl and child.tag != qn("w:sectPr"):
            doc._element.body.remove(child)
    setup_styles(doc)
    setup_section(doc.sections[0], False)
    props = doc.core_properties
    props.author = props.last_modified_by = props.comments = ""
    props.title = "低醇啤酒的风味缺口与缺测条件下的质量预测"
    math = {node.get("key"): node[0] for node in etree.parse(str(SUPPORT / "equations.xml")).getroot()}
    sheets = json.loads((HERE / "tables.json").read_text("utf-8"))
    body = (HERE / "manuscript.md").read_text("utf-8")
    appendix = (HERE / "appendix.md").read_text("utf-8")
    ordered_refs = list(dict.fromkeys(int(i) for i in REFERENCE.findall(body + appendix)))
    index = {old: new for new, old in enumerate(ordered_refs, 1)}
    lines = [raw.strip() for raw in (body+"\n"+appendix).splitlines() if raw.strip()]
    pointers, ledger = number_content(lines,sheets,math)
    supplement = False

    for raw in lines:
        line = REFERENCE.sub(lambda m: f"[{index[int(m[1])]}]", raw.strip())
        if not line:
            continue
        if line.startswith("# "):
            p = doc.add_paragraph(line[2:], "Title")
            p.paragraph_format.space_before = Pt(10)
        elif line.startswith("## "):
            title = line[3:]
            p = doc.add_heading(title, level=1)
            if supplement and not title.startswith("附录 A "):
                p.paragraph_format.page_break_before = True
            entry = pointers["sec",section_key(title)]
            anchor(p,entry["anchor"],entry["id"])
        elif line.startswith("### ") or line.startswith("#### "):
            level = 3 if line.startswith("#### ") else 2
            title = line.split(" ", 1)[1]
            if supplement:
                p = doc.add_paragraph(title, f"Supplement Heading {level}")
            else:
                p = doc.add_heading(title, level=level)
            entry = pointers["sec",section_key(title)]
            anchor(p,entry["anchor"],entry["id"])
        elif line == "@abstract":
            center(doc.add_paragraph("摘 要", "PaperFront"))
        elif line.startswith("@keywords "):
            p = doc.add_paragraph()
            p.add_run("关键词　").bold = True
            p.add_run(line.split(" ", 1)[1])
        elif line == "@contents":
            setup_section(doc.add_section(WD_SECTION.NEW_PAGE), False)
            center(doc.add_paragraph("目 录", "PaperFront"))
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(0)
            field(p, r'TOC \o "1-3" \h \z')
            setup_section(doc.add_section(WD_SECTION.NEW_PAGE), True)
        elif line == "@appendix":
            supplement = True
            doc.add_page_break()
        elif line.startswith("@fig "):
            key = line.split()[1]
            entry = pointers["fig",key]
            p = add_figure(doc,key,entry["number"])
            anchor(p,entry["anchor"],entry["id"])
        elif line.startswith("@table "):
            key = line.split()[1]
            entry = pointers["table",key]
            add_table(doc,sheets[key],entry["number"])
            caption = next(p for p in reversed(doc.paragraphs)
                           if p.text.startswith(f"表 {entry['number']}　"))
            anchor(caption,entry["anchor"],entry["id"])
            if key == "symbols":
                for row in doc.tables[-1].rows:
                    for cell in row.cells:
                        cell.paragraphs[0].paragraph_format.keep_with_next = True
        elif line.startswith("@eq "):
            key = line.split()[1]
            entry = pointers["eq",key]
            p = add_formula(doc,math[key],entry["number"])
            anchor(p,entry["anchor"],entry["id"])
        elif line == "@refs":
            doc.add_heading("参考文献", level=1)
            for i, old in enumerate(ordered_refs, 1):
                doc.add_paragraph(f"[{i}] {REFERENCES[old - 1]}", "PaperReference")
        elif line == "@code":
            source_appendix(doc,pointers["sec","F"])
        elif line.startswith("@"):
            raise ValueError(f"Unknown manuscript directive {line}")
        else:
            add_text(doc,line,pointers)
    (HERE / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    doc.save(HERE / (STEM + ".docx"))

if __name__ == "__main__":
    main()
