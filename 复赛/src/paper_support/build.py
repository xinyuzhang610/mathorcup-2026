"""Editable Word manuscript from official template, Office Math and checked tables."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape
from lxml import etree
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm,Pt
from template_style import PAPER,PROJECT,TEMPLATE,REFERENCE_HASH,element,set_styles,setup_section,field

BIB=[
"Schreurs M, Piampongsant S, Roncoroni M, et al. Predicting and improving complex beer flavor through machine learning. Nature Communications, 15:2368, 2024. DOI 10.1038/s41467-024-46346-0.",
"Schreurs M, et al. Data from Predicting and improving complex beer flavor through machine learning. Zenodo, v5, 2026. DOI 10.5281/zenodo.23765927.",
"Schreurs M, Piampongsant S, Theßeling F A, et al. Machine learning models identify compounds that mimic alcoholic flavor perception in alcohol-free beverages. Nature Communications, 17:12004, 2026. DOI 10.1038/s41467-026-79234-w.",
"Schreurs M, et al. Data from Machine learning models identify compounds that mimic alcoholic flavor perception in alcohol-free beverages. Zenodo, v7, 2026. DOI 10.5281/zenodo.23353985.",
"Stuart E A. Matching methods for causal inference: A review and a look forward. Statistical Science, 25(1):1–21, 2010. DOI 10.1214/09-STS313.",
"Ramsey I, Yang Q, Fisk I, et al. Assessing the sensory and physicochemical impact of reverse osmosis membrane technology to dealcoholize two different beer styles. Food Chemistry X, 10:100121, 2021. DOI 10.1016/j.fochx.2021.100121.",
"Piornos J A, Balagiannis D P, Methven L, et al. Elucidating the odor-active aroma compounds in alcohol-free beer and their contribution to the worty flavor. Journal of Agricultural and Food Chemistry, 68:10088–10096, 2020. DOI 10.1021/acs.jafc.0c03902.",
"Le Morvan M, Josse J, Moreau T, Scornet E, Varoquaux G. NeuMiss networks: differentiable programming for supervised learning with missing values. NeurIPS, 33:5980–5990, 2020. arXiv:2007.01627.",
"Wu T F, Lin C J, Weng R C. Probability estimates for multi-class classification by pairwise coupling. Journal of Machine Learning Research, 5:975–1005, 2004.",
"Romano Y, Patterson E, Candès E J. Conformalized quantile regression. NeurIPS, 32, 2019. arXiv:1905.03222.",
"Hollmann N, Müller S, Purucker L, et al. Accurate predictions on small data with a tabular foundation model. Nature, 637:319–326, 2025. DOI 10.1038/s41586-024-08328-6.",
"Qu J, Holzmüller D, Varoquaux G, Le Morvan M. TabICLv2: A better, faster, scalable, and open tabular foundation model. ICML, 2026. arXiv:2602.11139.",
"Prokhorenkova L, Gusev G, Vorobev A, Dorogush A V, Gulin A. CatBoost: unbiased boosting with categorical features. NeurIPS, 31, 2018. arXiv:1706.09516.",
"Krause A, Singh A, Guestrin C. Near-optimal sensor placements in Gaussian processes: Theory, efficient algorithms and empirical studies. Journal of Machine Learning Research, 9:235–284, 2008.",
"Ledoit O, Wolf M. A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88:365–411, 2004. DOI 10.1016/S0047-259X(03)00096-4.",
"Diquigiovanni J, Fontana M, Vantini S. Conformal Prediction Bands for Multivariate Functional Data. arXiv:2106.01792, 2021.",
]
def mi(s):return "<mi>"+escape(s)+"</mi>"
def mo(s):return "<mo>"+escape(s)+"</mo>"
def tx(s):return "<mo>,</mo><mspace width='1em'/>" if s.isspace() else "<mtext>"+escape(s)+"</mtext>"
def row(*v):return "<mrow>"+"".join(v)+"</mrow>"
def sub(a,b):return "<msub>"+mi(a)+mi(b)+"</msub>"
def power(a,b):return "<msup>"+a+mi(b)+"</msup>"
def frac(a,b):return "<mfrac>"+a+b+"</mfrac>"
def sigma(x):return "<munder>"+mo("∑")+mi(x)+"</munder>"
def mathbank():
    return {
        "contrast":row(mi("Δ"),mo("="),sub("ȳ","L"),mo("−"),frac(row(sub("ȳ","B"),mo("+"),sub("ȳ","P")),mi("2"))),
        "ridge":row(mi("β̂"),mo("="),tx("arg min  "),sigma("i"),power(row(mo("‖"),sub("y","i"),mo("−"),mi("b"),mo("−"),sub("φ","i"),mi("β"),mo("‖")),"2"),mo("+"),mi("λ"),power(row(mo("‖"),mi("β"),mo("‖")),"2")),
        "attribution":row(sub("δ","g"),mo("="),sigma("k : g ∈ Gₖ"),frac(row(sub("β","k"),mo("("),sub("φ̄","L,k"),mo("−"),sub("φ̄","R,k"),mo(")")),row(mo("|"),sub("G","k"),mo("|"))),mo(","),sigma("g"),sub("δ","g"),mo("="),sub("Δ","fit")),
        "posterior":row(sub("H","O"),mo("="),mi("I"),mo("+"),power(sub("F","O"),"T"),power(sub("D","O"),"−1"),sub("F","O"),tx("     "),sub("ẑ","M"),mo("="),sub("F","M"),power(sub("H","O"),"−1"),power(sub("F","O"),"T"),power(sub("D","O"),"−1"),sub("z","O")),
        "coupling":row(mi("L"),mo("("),mi("θ"),mo(")"),mo("="),sigma("a<b"),tx("CE"),mo("("),sub("q","ab"),mo(","),mi("σ"),mo("("),sub("θ","a"),mo("−"),sub("θ","b"),mo(")"),mo(")"),mo("+"),frac(mi("λ"),mi("2")),power(row(mo("‖"),mi("θ"),mo("−"),sub("θ","0"),mo("‖")),"2")),
        "loo":row(mi("P"),mo("="),mi("A"),mo("−"),frac(row(mi("A1"),power(mi("1"),"T"),mi("A")),row(power(mi("1"),"T"),mi("A1"))),tx("       "),sub("e","−i"),mo("="),frac(sub("(PY)","i"),sub("P","ii"))),
        "residual":row(sub("F̂","x"),mo("="),sigma("i"),sub("w","i"),mo("("),mi("x"),mo(")"),sub("δ","m(x)+eᵢ"),tx("       "),sigma("i"),sub("w","i"),mo("="),mi("1")),
        "ising":row(mi("p"),mo("("),mi("b"),mo("|"),mi("x"),mo(")"),mo("="),frac(row(mi("exp"),mo("{"),power(mi("b"),"T"),mi("u(x)"),mo("+"),sigma("j<k"),sub("J","jk"),sub("b","j"),sub("b","k"),mo("}")),row(sub("Z","x"))),tx("      "),sub("p","any"),mo("="),mi("1"),mo("−"),mi("p(0|x)")),
        "conformal":row(sub("s","i"),mo("="),"<munder>"+mi("max")+mi("j")+"</munder>",tx(" max"),mo("{"),frac(row(sub("l","ij"),mo("−"),sub("y","ij")),sub("s","j")),mo(","),frac(row(sub("y","ij"),mo("−"),sub("u","ij")),sub("s","j")),mo("}"),tx("     "),mi("k"),mo("="),mo("⌈"),mo("("),mi("n"),mo("+"),mi("1"),mo(")"),mo("·"),mi("0.90"),mo("⌉")),
        "information":row(sub("I","j"),mo("≤"),frac(mi("1"),mi("2")),mi("log"),mo("("),mi("1"),mo("+"),frac(row(sub("Var","c|O"),mo("("),sub("μ","c,j|O"),mo(")")),sub("v","j|O")),mo(")")),
        "region_v4":row(sub("s","I"),mo("="),tx("max"),mo("("),frac(row(mo("‖"),mi("δ"),mo("‖∞")),sub("r","B")),mo(","),frac(power(row(power(mi("δ"),"T"),power(mi("Σ"),"−1"),mi("δ")),"½"),sub("r","E")),mo(")")),
        "panel_v4":row(mi("α"),mo("="),mi("0.65"),mo("("),mi("1"),mo("−"),mo("|"),mi("2b"),mo("−"),mi("1"),mo("|"),mo(")"),mo(","),sub("u","soft"),mo("="),mo("("),mi("1"),mo("−"),mi("α"),mo(")"),mi("t"),mo("+"),mi("αb")),
    }
def omml():
    cache=PAPER/"equations.xml"
    office=Path("C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL")
    if office.is_file():
        sheet=etree.XSLT(etree.parse(str(office)));cache_root=etree.Element("equations")
        for k,x in mathbank().items():
            node=etree.SubElement(cache_root,"equation",key=k)
            xm=etree.fromstring(('<math xmlns="http://www.w3.org/1998/Math/MathML">'+x+"</math>").encode("utf-8"))
            node.append(sheet(xm).getroot())
        cache.write_bytes(etree.tostring(cache_root,encoding="utf-8",xml_declaration=True))
    return {e.get("key"):e[0] for e in etree.parse(str(cache)).getroot()}

def center(p):
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
    return p

def add_table(doc,spec,num):
    p=center(doc.add_paragraph(f"表 {num}　"+spec["title"],"PaperCaption"));p.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=0,cols=len(spec["head"]));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    borders=element("tblBorders")
    for key in ("top","bottom","left","right","insideH","insideV"):
        borders.append(element(key,val="single",sz=9,color="303739") if key in ("top","bottom") else element(key,val="nil"))
    t._tbl.tblPr.append(borders)
    for j,width in enumerate(spec["widths"]):t.columns[j].width=Cm(width)
    for i,vals in enumerate([spec["head"],*spec["rows"]]):
        r=t.add_row();r._tr.get_or_add_trPr().append(element("cantSplit"))
        if i==0:r._tr.get_or_add_trPr().append(element("tblHeader",val="true"))
        for j,val in enumerate(vals):
            c=r.cells[j];c.width=Cm(spec["widths"][j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i==0:
                edge=element("tcBorders");edge.append(element("bottom",val="single",sz=5,color="303739"));c._tc.get_or_add_tcPr().append(edge)
            p=c.paragraphs[0];p.style="PaperCell"
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 and i else WD_ALIGN_PARAGRAPH.CENTER
            compact=spec["title"]=="外层分区及内层选择"
            p.paragraph_format.space_after=Pt(1.2 if compact else 2.4);p.paragraph_format.space_before=Pt(.9 if compact else 1.8)
            run=p.add_run(str(val));run.bold=i==0
            if i<3 or i==len(spec["rows"]):p.paragraph_format.keep_with_next=True
    p=center(doc.add_paragraph("注　"+spec["note"],"PaperCaption"));p.paragraph_format.space_after=Pt(7)
    p.runs[0].font.size=Pt(8.4)
    for p0 in t.rows[-1].cells[-1].paragraphs:p0.paragraph_format.keep_with_next=True

def code_appendix(doc):
    doc.add_page_break();doc.add_heading("附录 F 计算源程序",1)
    doc.add_paragraph("以下是复核数据、训练、评价和绘图所用的本项目源码。文件名与交付包一致，可以直接使用包内的 UTF-8 原件运行。第三方库、公开预训练权重和 Microsoft Word 数学转换程序按各自发布方式获取。")
    named=["research.py","measure_v4.py","diagnostics_v4.py","visualization_review/apply_review.py"]
    for name in named:
        src=PROJECT/name
        if not src.is_file():raise FileNotFoundError(src)
        doc.add_heading(name,3)
        lines=src.read_text(encoding="utf-8-sig").rstrip().splitlines()
        for start in range(0,len(lines),22):
            p=doc.add_paragraph()
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT
            fmt=p.paragraph_format;fmt.first_line_indent=Pt(0);fmt.space_before=Pt(0);fmt.space_after=Pt(0)
            fmt.line_spacing=Pt(10.25);fmt.widow_control=False
            run=p.add_run("\n".join(lines[start:start+22]));run.font.name="Consolas";run.font.size=Pt(8.1)

def main():
    import csv
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--figures",type=Path,default=PROJECT/"visualization_review/baseline")
    cli.add_argument("--out",type=Path,default=PAPER)
    cli.add_argument("--stem",default="MathorCup_A_V4_候选研究论文")
    cli.add_argument("--reviewed",action="store_true",help="only for a verified apply_review output")
    a=cli.parse_args()
    if a.reviewed:
        record=json.loads((a.figures/"adoption.json").read_text("utf-8"))
        assert record["state"]=="USER_CONFIRMED",record["state"]
        assert all(hashlib.sha256((a.figures/(k+".png")).read_bytes()).hexdigest()==v["files"]["png"] for k,v in record["figures"].items())
    a.out.mkdir(exist_ok=True,parents=True)
    fig_path=a.figures
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()==REFERENCE_HASH
    tables=json.loads((PAPER/"tables.json").read_text("utf-8"))
    with (PROJECT/"figures/index.csv").open(encoding="utf-8-sig") as f:figs={r["figure"]:r["title"] for r in csv.DictReader(f)}
    eq=omml();doc=Document(TEMPLATE);root=doc._element.body
    for child in list(root):
        if child.tag!=qn("w:sectPr"):root.remove(child)
    set_styles(doc);setup_section(doc.sections[0],False)
    doc.core_properties.author="";doc.core_properties.last_modified_by="";doc.core_properties.comments="";doc.core_properties.title="低醇啤酒的风味缺口与缺测条件下的质量预测"
    nt=nf=0;ledger=[]
    main=(PAPER/"manuscript.md").read_text("utf-8")
    extra=(PAPER/"v4_chapter.md").read_text("utf-8").split("\n",1)[1]
    main=main.replace("@refs",extra+"\n@refs")
    for section in (main,(PAPER/"appendix.md").read_text("utf-8")):
        for line in section.splitlines():
            if not line:continue
            if line.startswith("# "):doc.add_paragraph(line[2:],"Title")
            elif line.startswith("## "):doc.add_heading(line[3:],1)
            elif line.startswith("### "):doc.add_heading(line[4:],2)
            elif line=="@abstract":
                center(doc.add_paragraph("摘 要","PaperFront"))
                notice="V4 科研稿 · 已应用人工图表决策" if a.reviewed else "V4 候选研究稿 · 图表待统一人工审核"
                center(doc.add_paragraph(notice,"PaperCaption"))
            elif line.startswith("@keywords "):doc.add_paragraph("关键词　"+line[10:])
            elif line=="@contents":
                setup_section(doc.add_section(WD_SECTION.NEW_PAGE),False)
                center(doc.add_paragraph("目 录","PaperFront"))
                p=doc.add_paragraph();p.paragraph_format.first_line_indent=Pt(0);field(p,r'TOC \o "1-1" \h \z \u')
                setup_section(doc.add_section(WD_SECTION.NEW_PAGE),True)
            elif line=="@appendix":doc.add_page_break()
            elif line.startswith("@fig "):
                tag=line.split()[1];nf+=1
                p=center(doc.add_paragraph());p.paragraph_format.keep_with_next=True
                p.add_run().add_picture(str(fig_path/(tag+".png")),width=Cm(15.7))
                center(doc.add_paragraph(f"图 {nf}　"+figs[tag],"PaperCaption"))
                ledger.append({"kind":"figure","number":nf,"source":tag,"title":figs[tag]})
            elif line.startswith("@table "):
                tag=line.split()[1];nt+=1;add_table(doc,tables[tag],nt)
                ledger.append({"kind":"table","number":nt,"source":tag,"title":tables[tag]["title"]})
            elif line.startswith("@eq "):
                p=center(doc.add_paragraph(style="PaperEquation"));p._p.append(copy.deepcopy(eq[line.split()[1]]))
            elif line=="@refs":
                doc.add_heading("参考文献",1)
                for i,ref in enumerate(BIB,1):doc.add_paragraph(f"[{i}] {ref}","PaperReference")
            elif line=="@code":code_appendix(doc)
            else:doc.add_paragraph(line)
    (a.out/"ledger.json").write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding="utf-8")
    doc.save(a.out/(a.stem+".docx"))
if __name__=="__main__":main()
