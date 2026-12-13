"""Validate the final Word/PDF, figures, source tables and frozen outcome numbers."""
import csv
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

P=Path(__file__).resolve().parent
ROOT=P.parent
NS={"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main","m":"http://schemas.openxmlformats.org/officeDocument/2006/math"}
W="{"+NS["w"]+"}"
def words(e):
    return "".join(t.text or "" for t in e.findall(".//w:t",NS))
def check():
    base=P/"MathorCup_A_V4_候选研究论文"
    with ZipFile(base.with_suffix(".docx")) as z:
        assert z.testzip() is None
        doc=ET.fromstring(z.read("word/document.xml"))
        assert not any(words(ET.fromstring(z.read(f))).strip() for f in z.namelist() if re.fullmatch("word/header[0-9]+.xml",f))
        rules=json.loads((P/"tables.json").read_text("utf-8"))
        ledger=json.loads((P/"ledger.json").read_text("utf-8"))
        target=[v for v in ledger if v["kind"]=="table"]
        tabs=doc.findall("./w:body/w:tbl",NS)
        assert len(tabs)==len(target)==len(rules)
        cells=0
        for tbl,mark in zip(tabs,target,strict=True):
            borders=tbl.find("./w:tblPr/w:tblBorders",NS)
            assert {e.tag.split("}")[-1] for e in borders if e.get(W+"val")=="single"}=={"top","bottom"}
            spec=rules[mark["source"]]
            expected=[spec["head"],*spec["rows"]]
            for idx,(row,vals) in enumerate(zip(tbl.findall("./w:tr",NS),expected,strict=True)):
                assert [words(u) for u in row.findall("./w:tc",NS)]==vals
                cells+=len(vals)
                for cell in row.findall("./w:tc",NS):
                    bs=cell.findall("./w:tcPr/w:tcBorders/w:bottom",NS)
                    assert len(bs)==(idx==0)
            assert tbl.find("./w:tr/w:trPr/w:tblHeader",NS) is not None
        pars=doc.findall("./w:body/w:p",NS); figs=[];caps=[];notes=[]
        for para in pars:
            t=words(para)
            if re.match(r"^图 \d+　",t):figs.append(t)
            elif re.match(r"^表 \d+　",t):caps.append(t)
            elif t.startswith("注　"):notes.append(t)
            else:continue
            assert para.find("./w:pPr/w:jc",NS).get(W+"val")=="center",t
        assert len(figs)==len(doc.findall(".//w:drawing",NS))==20
        assert len(caps)==len(notes)==23
        assert all(len(t)<35 for t in figs)
        assert len(doc.findall("./w:body/w:p//m:oMath",NS))==12
        embedded=sorted(hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist() if k.startswith("word/media/") and k.endswith(".png"))
        expected=sorted(hashlib.sha256((ROOT/"visualization_review/baseline"/(k["source"]+".png")).read_bytes()).hexdigest()
                        for k in ledger if k["kind"]=="figure")
        assert embedded==expected
    reader=PdfReader(base.with_suffix(".pdf"))
    pages=[(p.extract_text() or "").strip() for p in reader.pages]
    assert "目 录" in pages[1] and "研究对象与问题" in pages[2]
    app=next(i+1 for i,p in enumerate(pages) if i>=2 and "附录 A 参照缺失与机制检验" in p[:115])
    source=next(i+1 for i,p in enumerate(pages) if i>=2 and "附录 F 计算源程序" in p[:115])
    assert app-3<=30 and source-3>=30
    for i,p in enumerate(pages[2:],1):assert p.splitlines()[0].strip()==str(i),(i,p[:16])
    assert all(len(t)>70 for t in pages)
    txt="".join(pages[:source-1])
    assert "0.485" in txt and "0.401" in txt and "0.688" in txt and "0.2344" in txt and "5980" in txt and "0.2332" in txt and "0.4413" in txt
    index=pd.read_csv(ROOT/"figures/index.csv")
    assert index.panels.sum()==41
    folder=ROOT/"visualization_review"
    manifest=json.loads((folder/"manifest.json").read_text("utf-8"))
    entries={q["id"]:q for q in manifest["figures"]}
    assert set(index.figure)==set(entries)
    for f in index.figure:
        for ext in ("png","svg","pdf"):assert (folder/"baseline"/(f+"."+ext)).stat().st_size>4000
        assert (folder/entries[f]["data"]["file"]).is_file()
        with Image.open(folder/"baseline"/(f+".png")) as im:assert min(im.info["dpi"])>299
        assert ET.parse(folder/"baseline"/(f+".svg")).getroot().tag.endswith("svg")
    facts=pd.read_csv(ROOT/"reference/v3/generations.csv").query("name=='V3' and partition=='paired' and mechanism=='mcar' and rate==.7").iloc[0]
    assert np.isclose(facts.f1,.401,atol=.0005) and np.isclose(facts.mae,.445,atol=.0005)
    source_inputs=json.loads((ROOT/"inputs/BUNDLED_SHA256.json").read_text("utf-8"))
    assert all(hashlib.sha256((ROOT/"inputs"/k).read_bytes()).hexdigest()==v for k,v in source_inputs.items())
    qa={"pdf_pages":len(pages),"abstract_and_contents":2,"main_including_references":app-3,
        "physical_appendix_start":app,"physical_code_start":source,"scientific_pages_excluding_front_and_code":source-3,
        "scientific_section_with_front":source-1,"source_pages":len(pages)-source+1,"native_word_equations":12,
        "three_rule_tables":len(tabs),"centered_table_notes":len(notes),"checked_word_table_cells":cells,
        "figure_groups":len(figs),"panels":int(index.panels.sum()),"short_centered_captions":len(figs),
        "verified_source_hashes":len(source_inputs),"page_numbering":"1 to "+str(len(pages)-2),
        "word_sha256":hashlib.sha256(base.with_suffix(".docx").read_bytes()).hexdigest(),
        "pdf_sha256":hashlib.sha256(base.with_suffix(".pdf").read_bytes()).hexdigest()}
    (ROOT/"results/paper_audit.json").write_text(json.dumps(qa,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(qa,ensure_ascii=False))
if __name__=="__main__":check()
