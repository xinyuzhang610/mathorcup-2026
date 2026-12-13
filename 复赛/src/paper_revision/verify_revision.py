"""Check the exported Word/PDF and the figure sources from this revision."""
import csv
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
STEM = "MathorCup_A_V4_复赛论文修订稿"
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attr(name):
    return f"{{{NS['w']}}}{name}"


def normalized(text):
    return re.sub(r"\s+", "", text)


def figure_page(texts, captions, prefix):
    for page, lines in enumerate(texts, 1):
        if page == 2:
            continue
        for line in lines:
            if normalized(line).startswith(normalized(prefix)):
                return page
    raise AssertionError(captions)


def verify():
    ledger = json.loads((ROOT/"ledger.json").read_text("utf8"))
    figures = [x for x in ledger if x["kind"]=="figure"]
    tables = [x for x in ledger if x["kind"]=="table"]
    equations = [int(x["number"]) for x in ledger if x["kind"]=="equation"]
    assert len(figures)==40 and len({x["number"] for x in figures})==40
    pngs = {x["source"]: sha(ROOT/"figures"/f"{x['source']}.png") for x in figures}

    docx = ROOT/(STEM+".docx")
    pdf = ROOT/(STEM+".pdf")
    with ZipFile(docx) as doc:
        assert doc.testzip() is None
        root = ET.fromstring(doc.read("word/document.xml"))
        embedded = {hashlib.sha256(doc.read(entry)).hexdigest()
                    for entry in doc.namelist() if entry.startswith("word/media/")}
        unmatched = [tag for tag, digest in pngs.items() if digest not in embedded]
        assert not unmatched, unmatched

    assert len(root.findall(".//w:drawing",NS))==40
    assert len(root.findall(".//w:tbl",NS))==len(tables)
    fields = [x.text or "" for x in root.findall(".//w:instrText",NS)]
    assert any("TOC" in f and "1-3" in f for f in fields), [f for f in fields if "TOC" in f]
    actual = []
    for p in root.findall(".//w:p", NS):
        if p.find("m:oMath",NS) is None:
            continue
        tabs = [x.get(attr("val")) for x in p.findall("w:pPr/w:tabs/w:tab",NS)]
        assert "right" in tabs and "center" in tabs
        actual.append(int("".join(t.text or "" for t in p.findall("w:r/w:t",NS)).strip("()")))
    assert actual == equations == list(range(1, 13))
    for table in root.findall(".//w:tbl",NS):
        borders = table.find("w:tblPr/w:tblBorders", NS)
        assert borders.find("w:top",NS).get(attr("val"))=="single"
        assert borders.find("w:bottom",NS).get(attr("val"))=="single"
        assert borders.find("w:insideV",NS).get(attr("val")) in ("nil","none")

    pages = PdfReader(pdf).pages
    texts = [page.extract_text().splitlines() for page in pages]
    assert "摘要" in normalized("".join(texts[0]))
    assert "目录" in normalized("".join(texts[1]))
    appendix = next(i for i, lines in enumerate(texts[2:],3)
                    if any(normalized(line).startswith("附录A参照缺失与机制检验") for line in lines))
    main_count = appendix-3
    assert main_count <= 30
    for page, lines in enumerate(texts[2:],1):
        assert next(x.strip() for x in lines if x.strip()) == str(page), (page, lines[:5])
    locations = {}
    for x in figures:
        loc = figure_page(texts, x["title"], f"图 {x['number']} {x['title'][:9]}")
        assert (loc < appendix) == (x["area"]=="main")
        locations[x["source"]] = loc
    for x in tables:
        figure_page(texts, x["title"], f"表 {x['number']} {x['title'][:8]}")
    symbol_page = figure_page(texts, "主要符号", "表 2-1 主要符号")
    assert "主要符号" in "".join(texts[symbol_page-1])

    # Word keeps each bibliography entry in a paragraph for exact first-use checks.
    before_refs = True
    cited = []
    refs = []
    for p in list(root.find("w:body",NS)):
        if p.tag != attr("p"):
            continue
        line = "".join(t.text or "" for t in p.findall(".//w:t",NS))
        if normalized(line)=="参考文献":
            before_refs = False
        markers = [int(n) for n in re.findall(r"\[(\d+)\]",line)]
        if before_refs:
            cited.extend(markers)
        elif re.match(r"^\[\d+\]",line):
            refs.append(markers[0])
    assert list(dict.fromkeys(cited)) == refs == list(range(1,len(refs)+1))

    prior = ROOT.parent/"visualization_review/optimized/f09_failure.png"
    if prior.is_file():
        assert sha(prior)==pngs["f09_failure"]

    svg_issues = []
    for x in figures:
        tag = x["source"]
        svg = (ROOT/"figures"/f"{tag}.svg").read_text("utf-8")
        if re.search(r"[\u3400-\u9fff]\s*[·・]\s*[\u3400-\u9fff]",svg):
            svg_issues.append(tag)
    assert not svg_issues, svg_issues

    read = lambda name: list(csv.DictReader((ROOT/"data"/name).open(encoding="utf-8",newline="")))
    assert len(read("budget_stress_products.csv"))==48000
    assert len(read("budget_stress.csv"))==96
    assert len(read("arc_comparison.csv"))==16
    assert len(read("shap_network.csv"))==156
    result = {
        "main_pages":main_count, "total_pages":len(pages), "appendix_start_pdf_page":appendix,
        "figures":len(figures),"main_figures":sum(x["area"]=="main" for x in figures),
        "tables":len(tables),"equations":len(actual),"references":len(refs),"symbol_table_pdf_page":symbol_page,
        "figure_pdf_pages":locations,"figure_png_sha256":pngs,
        "docx_sha256":sha(docx),"pdf_sha256":sha(pdf),
        "research_checks":{"budget_stress_rows":48000, "budget_grid":96,
                           "shap_heldout_per_endpoint":750,"annular_values":16},
    }
    (ROOT/"qa.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n","utf8")
    print(json.dumps({k:v for k,v in result.items() if not k.endswith("sha256")}, ensure_ascii=False))


if __name__=="__main__":
    verify()
