"""Build and verify a local research release in an isolated extracted directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "MathorCup_A_V3_终极科研交付.zip"
MANIFEST = ROOT / "DELIVERY_MANIFEST.json"
RESULT = ROOT / "results/final_archive_qa.json"
DIRS = ("demo", "evidence", "figures", "inputs", "models", "paper", "reference", "results", "v1src", "weights")
IGNORED = {".partial", ".pending", ".download", ".pyc", ".zip"}

def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_frozen():
    evidence = json.loads((ROOT / "evidence/freeze.json").read_text("utf-8"))
    result = {}
    for name, tag in [("autonomous_solution", "V1"), ("autonomous_solution_v2", "V2")]:
        old = ROOT.with_name(name)
        info = evidence[tag]
        assert sha_file(old / "DELIVERY_MANIFEST.json") == info["manifest"]
        assert sha_file(old / info["archive"]) == info["sha256"]
        checks = json.loads((old / "DELIVERY_MANIFEST.json").read_text("utf-8"))["deliverables"]
        assert len(checks) == info["files"]
        assert all(sha_file(old / p) == h["sha256"] for p,h in checks.items())
        result[tag] = len(checks)
    official = ROOT / "inputs/official"
    source = ROOT.parent.parent / "2026年MathorCup大数据挑战赛-赛道A复赛"
    works = [p for p in official.rglob("*") if p.is_file()]
    assert len(works) == 10 and all(sha_file(p) == sha_file(source / p.relative_to(official)) for p in works)
    return result,len(works)

def source_files():
    candidates = [p for p in ROOT.glob("*") if p.is_file() and p.suffix in (".py", ".md", ".txt")]
    for name in DIRS:
        candidates.extend((ROOT/name).rglob("*"))
    return sorted(p for p in candidates if p.is_file() and not p.name.startswith("~$")
                  and p.suffix not in IGNORED and "__pycache__" not in p.parts and p not in (MANIFEST,RESULT))

def verify_links(files):
    targets=set(files)|{MANIFEST,RESULT}
    total=0
    for file in [*ROOT.glob("*.md"),ROOT/"evidence/SOURCES.md"]:
        text=file.read_text("utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if "://" in link or link.startswith("#"):
                continue
            target=(file.parent / unquote(link).split("#",1)[0]).resolve()
            if target.is_dir():
                assert any(target in p.parents for p in files), (file,link)
            else:
                assert target in targets, (file,link)
            total+=1
    return total

def check_process(python, args, cwd):
    env=os.environ.copy()
    env.update({"HF_HUB_OFFLINE":"1","TABPFN_DISABLE_TELEMETRY":"1","HF_HUB_DISABLE_TELEMETRY":"1"})
    process=subprocess.run([str(python),"-B","-X","utf8",*args],cwd=cwd,env=env,capture_output=True,encoding="utf-8",errors="replace")
    if process.returncode:
        raise RuntimeError(process.stdout+"\n"+process.stderr)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tabicl-python",type=Path,required=True,help="Interpreter with TabICL and CPU Torch")
    args=parser.parse_args()
    historical,n_official=verify_frozen()
    files=source_files()
    links=verify_links(files)
    entries={f.relative_to(ROOT).as_posix():{"bytes":f.stat().st_size,"sha256":sha_file(f)} for f in files}
    for tag in ("icl","pfn"):
        ckpt=json.loads((ROOT/"evidence"/f"checkpoint_{tag}.json").read_text("utf-8"))
        assert entries["weights/"+ckpt["file"]]["sha256"]==ckpt["sha256"]
    papers=json.loads((ROOT/"results/paper_audit.json").read_text("utf-8"))
    assert entries["paper/MathorCup_A_V3_研究论文.pdf"]["sha256"]==papers["pdf_sha256"]
    assert entries["paper/MathorCup_A_V3_研究论文.docx"]["sha256"]==papers["word_sha256"]
    MANIFEST.write_text(json.dumps({"version":"V3.0","scope":"Local research prototype","deliverables":entries,
                                    "verified_historical":historical,"official_source_files":n_official,"local_links":links},
                                   ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    pending=PACKAGE.with_suffix(".pending")
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=5) as z:
        for path in [*files,MANIFEST]:
            z.write(path,path.relative_to(ROOT).as_posix())
    scratch=ROOT/"scratch"
    scratch.mkdir(exist_ok=True)
    with ZipFile(pending) as z,tempfile.TemporaryDirectory(dir=scratch,prefix="extract_qa_") as td:
        assert set(z.namelist())==set(entries)|{MANIFEST.name}
        assert z.testzip() is None
        for name,entry in entries.items():
            with z.open(name) as data:
                assert hashlib.file_digest(data,"sha256").hexdigest()==entry["sha256"]
            assert z.getinfo(name).file_size==entry["bytes"]
        z.extractall(td)
        isolated=Path(td)
        check_process(sys.executable,["paper/audit.py"],isolated)
        check_process(sys.executable,["verify.py","--replay"],isolated)
        replay=json.loads((isolated/"results/verification_replay.json").read_text("utf-8"))
        assert replay["historic_artifacts_verified"]=={}
        assert replay["selected_out_of_fold_rows"]==10000
        assert all(replay["independent_refit_bytes_equal"].values())
        check_process(sys.executable,["predict.py","demo/heavy_input.csv","--rate",".7","--out","default_heavy"],isolated)
        assert sha_file(isolated/"default_heavy/style_risk.csv")==sha_file(ROOT/"demo/heavy/style_risk.csv")
        check_process(args.tabicl_python.resolve(),["predict.py","demo/heavy_input.csv","--rate",".7","--style-head","hybrid",
                                                   "--risk-head","calibrated","--interval","conditional","--out","tabicl_heavy"],isolated)
        assert sha_file(isolated/"tabicl_heavy/style_risk.csv")==sha_file(ROOT/"demo/hybrid/style_risk.csv")
    pending.replace(PACKAGE)
    report={"file":PACKAGE.name,"bytes":PACKAGE.stat().st_size,"sha256":sha_file(PACKAGE),"members":len(entries)+1,
            "crc_and_file_sha256_verified":True,"official_file_copies_verified":n_official,
            "historic_source_files_verified":historical,"checked_relative_index_links":links,
            "extracted_run_using_same_machine_interpreters":{
                "looked_up_historical_sibling_directories":replay["historic_artifacts_verified"],
                "word_pdf_and_figures_audit":"passed","core_prediction":"passed","tabicl_prediction_no_network":"passed",
                "independent_refit_bytes_equal":replay["independent_refit_bytes_equal"]}}
    RESULT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(RESULT.read_text("utf-8"))

if __name__=="__main__":
    main()
