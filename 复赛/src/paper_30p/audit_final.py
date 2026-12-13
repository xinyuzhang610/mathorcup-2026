"""Audit the independently published paper against the frozen revision."""
from collections import Counter
from csv import DictReader
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"paper_revision"
NEW_STEM = "MathorCup_A_复赛论文终稿30页版"
OLD_STEM = "MathorCup_A_V4_复赛论文修订稿"
TEAM_NUMBER = "MCB2603302"
NS = {
    "w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m":"http://schemas.openxmlformats.org/officeDocument/2006/math",
    "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
    "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def value(tag):
    pre, local = tag.split(":")
    return f"{{{NS[pre]}}}{local}"


def readj(path):
    return json.loads(path.read_text("utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(DictReader(handle))


def one(records,**filters):
    item, = [r for r in records if all(r[k]==str(v) for k,v in filters.items())]
    return item


def normalized(s):
    return re.sub(r"\s+","",s)


def text(node):
    return "".join(t.text or "" for t in node.findall(".//w:t",NS))


def math_content(node):
    # Word can normalize layout attributes on save. Preserve the math structure,
    # exact token text, and explicit mathematical values rather than run styling.
    if node.tag.split("}")[-1] == "rPr":
        return None
    return (node.tag, node.text.strip() if node.text else "",
            tuple(sorted(node.attrib.items())),
            tuple(val for child in node if (val := math_content(child)) is not None))


def captions(ledger, kind):
    return [item for item in ledger if item["kind"]==kind]


def caption_index(lines, prefix, page=None):
    for i,parts in enumerate(lines, 1):
        if i==2 or (page is not None and page!=i):
            continue
        for line in parts:
            if normalized(line).startswith(normalized(prefix)):
                return i
    raise AssertionError((prefix,page))


def check_structure(ledger):
    old_ledger=readj(BASE/"ledger.json")
    new_figs=captions(ledger,"figure")
    old_figs={x["source"]:x for x in captions(old_ledger,"figure")}
    assert len(new_figs)==len(old_figs)==40
    assert {x["source"] for x in new_figs}==set(old_figs)
    copied_files=sorted(p.name for p in (HERE/"figures").iterdir() if p.is_file())
    assert copied_files==sorted(p.name for p in (BASE/"figures").iterdir() if p.is_file())
    for name in copied_files:
        assert sha((HERE/"figures"/name).read_bytes())==sha((BASE/"figures"/name).read_bytes()), name

    tables=readj(HERE/"tables.json")
    previous_tables=readj(BASE/"tables.json")
    split=("v4_style_routes","v4_risk_routes","v4_region_routes")
    for key, spec in previous_tables.items():
        if key=="v4_routes":
            assert [row for k in split for row in tables[k]["rows"]]==spec["rows"]
            assert all(tables[k]["head"]==spec["head"] for k in split)
        else:
            assert tables[key]["head"]==spec["head"] and tables[key]["rows"]==spec["rows"], key
    assert set(tables)==(previous_tables.keys()-{"v4_routes"}) | set(split) | {"default_performance"}
    assert len(tables["default_performance"]["rows"])==8
    return old_ledger, old_figs, copied_files, tables


def check_doc(new_doc, ledger, old_ledger, tables):
    with ZipFile(BASE/(OLD_STEM+".docx")) as old:
        old_xml=ET.fromstring(old.read("word/document.xml"))
    with ZipFile(new_doc) as doc:
        assert doc.testzip() is None
        xml=ET.fromstring(doc.read("word/document.xml"))
        rels=ET.fromstring(doc.read("word/_rels/document.xml.rels"))
        images={rel.get("Id"):rel.get("Target") for rel in rels if rel.get("Type").endswith("/image")}
        pngs={}
        actual_blips=xml.findall(".//a:blip",NS)
        figure_records=captions(ledger,"figure")
        for rec,blip in zip(figure_records, actual_blips, strict=True):
            tag=rec["source"]
            digest=sha(doc.read("word/"+images[blip.get(value("r:embed"))]))
            assert digest==sha((HERE/"figures"/f"{tag}.png").read_bytes()), tag
            pngs[tag]=digest
        core=ET.fromstring(doc.read("docProps/core.xml"))
        for item in core:
            if item.tag.split("}")[-1] in {"creator","lastModifiedBy"}:
                assert not item.text, item.text
        for name in doc.namelist():
            if re.fullmatch(r"word/header\d+\.xml",name):
                assert not text(ET.fromstring(doc.read(name))).strip(), name

    previous_math=dict(zip([x["source"] for x in captions(old_ledger,"equation")],
                           map(math_content,old_xml.findall(".//m:oMath",NS)),strict=True))
    for rec, node in zip(captions(ledger,"equation"),xml.findall(".//m:oMath",NS),strict=True):
        assert previous_math[rec["source"]]==math_content(node), rec["source"]
    assert len(previous_math)==12
    for p, record in zip((p for p in xml.findall(".//w:p",NS) if p.find("m:oMath",NS) is not None),
                         captions(ledger,"equation"),strict=True):
        tab_align=[t.get(value("w:val")) for t in p.findall("w:pPr/w:tabs/w:tab",NS)]
        assert "center" in tab_align and "right" in tab_align
        assert text(p).endswith(f"({record['number']})")

    cells=0
    cover, *scientific_tables = xml.findall(".//w:tbl",NS)
    cover_cells = [[text(cell) for cell in row.findall("w:tc",NS)]
                   for row in cover.findall("w:tr",NS)]
    assert cover_cells == [["队伍编号", TEAM_NUMBER], ["赛道", "（A）"]], cover_cells
    assert xml.find("w:body", NS)[0] == cover
    for node,rec in zip(scientific_tables,captions(ledger,"table"),strict=True):
        spec=tables[rec["source"]]
        wanted=[spec["head"],*spec["rows"]]
        observed=[[text(cell) for cell in row.findall("w:tc",NS)] for row in node.findall("w:tr",NS)]
        assert observed==wanted, rec["source"]
        cells+=sum(map(len,observed))
        borders=node.find("w:tblPr/w:tblBorders",NS)
        assert [borders.find(f"w:{b}",NS).get(value("w:val")) for b in ("top","bottom","insideV")]==["single","single","nil"]
        assert node.find("w:tr/w:trPr/w:tblHeader",NS) is not None

    bookmarks={e.get(value("w:name")) for e in xml.findall(".//w:bookmarkStart",NS)}
    links=[e.get(value("w:anchor")) for e in xml.findall(".//w:hyperlink",NS)]
    references=[n for n in links if n and re.match(r"^(fig|table|eq|sec)_",n)]
    assert references and set(references)<=bookmarks
    assert all(r["anchor"] in bookmarks for r in ledger)
    assert any("TOC" in (n.text or "") for n in xml.findall(".//w:instrText",NS))

    paras=[text(p) for p in xml.find("w:body",NS).findall("w:p",NS)]
    ref_at=paras.index("参考文献")
    code_at=paras.index("附录 F 计算源程序")
    assert len(re.findall(r"\{\{(?:fig|table|eq|sec):","".join(paras[:code_at])))==0
    assert len(references)==sum(
        len(re.findall(r"\{\{(?:fig|table|eq|sec):", (HERE/name).read_text("utf8")))
        for name in ("manuscript.md","appendix.md")
    )
    cited=[int(x) for p in paras[:ref_at] for x in re.findall(r"\[(\d+)\]",p)]
    printed=[int(m[1]) for p in paras[ref_at+1:] if (m:=re.match(r"^\[(\d+)\]",p))]
    assert list(dict.fromkeys(cited))==printed==list(range(1,20))
    return pngs, cells, len(references)


def check_pdf(pdf,ledger):
    reader=PdfReader(pdf)
    pages=reader.pages
    assert not (reader.metadata or {}).get("/Author"), reader.metadata
    assert all(abs(float(p.mediabox.width)-595.28)<2 and abs(float(p.mediabox.height)-841.89)<2 for p in pages)
    content=[page.extract_text().splitlines() for page in pages]
    assert "摘要" in normalized("".join(content[0])) and "关键词" in normalized("".join(content[0]))
    cover = normalized("".join(content[0]))
    assert normalized(f"队伍编号{TEAM_NUMBER}赛道（A）") in cover
    assert "目录" in normalized("".join(content[1]))
    assert all(not any(line.strip().isdecimal() for line in content[i]) for i in (0, 1))
    required=["低醇风味诊断补充证据","风格分类与感官预测的完整验证","风险预测、校准与联合不确定性",
              "自适应检测与预算优化","实验复现与计算核验","计算源程序"]
    sections={letter:caption_index(content,f"附录 {letter} {title}") for letter,title in zip("ABCDEF",required,strict=True)}
    assert list(sections.values())==sorted(set(sections.values()))
    assert all(f"附录{letter}{title}" in normalized("".join(content[1]))
               for letter,title in zip("ABCDEF",required,strict=True))
    for page,lines in enumerate(content[2:],1):
        assert next(x.strip() for x in lines if x.strip())==str(page), (page,lines[:3])
    main_count=sections["A"]-3
    assert main_count==30 and caption_index(content,"参考文献")<sections["A"], main_count
    figure_pages={}
    table_pages={}
    for rec in ledger:
        if rec["kind"]=="equation":
            continue
        lead="图" if rec["kind"]=="figure" else "表"
        page=caption_index(content,f"{lead} {rec['number']} {rec['title'][:9]}")
        area=rec["area"]
        if area=="main":
            assert page<sections["A"], rec
        else:
            next_letter=chr(ord(area)+1)
            assert sections[area]<=page<sections.get(next_letter,len(pages)+1), rec
        (figure_pages if lead=="图" else table_pages)[rec["source"]]=page
    assert figure_pages["generation_ring"]>=caption_index(content,"6 综合性能评价与检测策略优化")
    assert caption_index(content,"5.6 以整酒为单位的联合不确定性")<figure_pages["generation_ring"]
    assert sections["A"]<=figure_pages["forest_radial"]<sections["B"]
    assert sum(bool(page.get("/Annots")) for page in pages)>8
    return len(pages),main_count,sections,figure_pages,table_pages


def check_science():
    root=HERE.parent
    result=root/"results"
    source=root/"reference/v3"
    official=readj(root/"inputs/evidence/DATA_AUDIT_RESULTS.json")
    scope=readj(result/"q1_scope.json")
    assert official["shape"]["1.csv"]["rows"]==250
    assert sum(official["fine_style_counts"].values())==250
    assert scope["reference_counts"]==[31,11] and scope["low"]==8 and scope["eligible_full"]==242
    assert official["correlation"]["2"]["spearman"]["matched_under_1e_7"]==53361
    gap=rows(result/"q1_gaps.csv")
    beer=one(gap,field="body")
    after=one(gap,field="aftertaste")
    esters=one(gap,field="F_esters_all")
    assert [(f"{float(r['observed']):.3f}",f"{float(r['fitted']):.3f}") for r in (beer,after)]==[("-0.739","-0.421"),("-0.867","-0.608")]
    assert float(esters["observed"])<0<float(esters["fitted"])
    ext=rows(result/"q1_external_rank.csv")
    for group,count,rho in [("all",174,"0.688"),("NABLAB",38,"0.403"),("BEER",136,"0.726")]:
        r=one(ext,field="body",group=group,n=count)
        assert f"{float(r['rho']):.3f}"==rho
    assert float(one(ext,field="F_esters_all",group="NABLAB",n=36)["lo"])<0<float(one(ext,field="F_esters_all",group="NABLAB",n=36)["hi"])
    g=rows(source/"generations.csv")
    m0=one(g,partition="paired",mechanism="mcar",name="V3",rate="0.0")
    m7=one(g,partition="paired",mechanism="mcar",name="V3",rate="0.7")
    assert f"{1-float(m7['f1'])/float(m0['f1']):.1%}"=="10.4%"
    assert f"{float(m7['mae'])/float(m0['mae'])-1:.1%}"=="2.7%"
    assert (m7["n_beers"],m7["n_predictions"])==("250","750")
    assert one(g,partition="alternate",mechanism="mcar",name="V3",rate="0.7")["n_predictions"]=="250"
    metrics=rows(result/"v4_summary.csv")
    m=one(metrics,partition="alternate",mechanism="mcar",rate="0.7",route="intersection")
    assert (f"{float(m['inside']):.1%}",f"{float(m['outer']):.1%}")==("86.8%","91.6%")
    intervals=rows(source/"candidate_metrics.csv")
    m=one(intervals,partition="alternate",mechanism="mcar",rate="0.7",route="tolerance_upper")
    assert (f"{float(m['region']):.1%}",f"{float(m['width']):.3f}")==("91.2%","4.371")
    deltas=rows(result/"v4_deltas.csv")
    for filters in (
        {"partition":"alternate","setting":"0.7","route":"conditional_fusion"},
        {"partition":"paired","setting":"0.7","route":"exchangeable_panel"},
    ):
        m=one(deltas,**filters)
        assert float(m["lo"])<0<float(m["hi"])
    stress=rows(BASE/"data/budget_stress_products.csv")
    assert Counter("paired" if int(r["repeat"])<3 else "alternate" for r in stress)=={"paired":36000,"alternate":12000}
    aggregate=rows(BASE/"data/budget_stress.csv")
    assert len(aggregate)==96
    m=one(aggregate,partition="paired",route="v3_bound",budget=68,loss="0.5")
    assert (f"{float(m['f1']):.3f}",f"{float(m['mae']):.3f}")==("0.397","0.453")
    assert {(r["endpoint"],r["rows"]) for r in rows(BASE/"data/shap_scores.csv")}=={("酒体","750"),("余味","750")}
    return {"official_beers":250,"primary_predictions_per_scenario":750,"alternate_predictions_per_scenario":250,
            "external_rank_sample":174,"low_alcohol_external_rank_sample":38,"budget_stress_predictions":len(stress),
            "budget_stress_cells":len(aggregate)}


def main():
    previous=readj(BASE/"qa.json")
    for ext in ("docx","pdf"):
        assert sha((BASE/(OLD_STEM+"."+ext)).read_bytes())==previous[ext+"_sha256"], ext
    prior_dir = HERE.parent / "paper_final"
    prior = readj(prior_dir / "audit_final.json")
    for ext in ("docx", "pdf"):
        old_final = prior_dir / ("MathorCup_A_复赛论文终稿优化版." + ext)
        assert sha(old_final.read_bytes()) == prior[ext + "_sha256"], ext
    ledger=readj(HERE/"ledger.json")
    old_ledger,old_figs,copied_files,tables=check_structure(ledger)
    new_doc=HERE/(NEW_STEM+".docx")
    pdf=HERE/(NEW_STEM+".pdf")
    pngs,cells,links=check_doc(new_doc,ledger,old_ledger,tables)
    total,main_count,appendix_pages,figure_pages,table_pages=check_pdf(pdf,ledger)
    science=check_science()
    out={
        "main_pages_including_references":main_count, "total_pdf_pages":total,
        "team_number":TEAM_NUMBER, "track":"A", "first_numbered_pdf_page":3,
        "last_main_pdf_page":main_count+2,
        "appendix_start_pdf_pages":appendix_pages, "figure_groups":len(pngs),
        "figure_files_copied_unchanged":len(copied_files), "editable_tables":len(tables),
        "table_cells_compared":cells, "editable_equations_unchanged":12, "linked_cross_references":links,
        "references":19,"baseline_verified_sha256":{"docx":previous["docx_sha256"],"pdf":previous["pdf_sha256"]},
        "science":science,
        "docx_sha256":sha(new_doc.read_bytes()), "pdf_sha256":sha(pdf.read_bytes()),
        "figures":[dict(r,pdf_page=figure_pages[r["source"]],old_number=old_figs[r["source"]]["number"],
                        png_sha256=pngs[r["source"]]) for r in captions(ledger,"figure")],
        "tables":[dict(r,pdf_page=table_pages[r["source"]]) for r in captions(ledger,"table")],
    }
    (HERE/"audit_final.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n","utf8")
    print(json.dumps({k:v for k,v in out.items() if k not in {"tables","figures"}},ensure_ascii=False))


if __name__=="__main__":
    main()
