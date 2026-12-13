"""Write and verify a portable local V4 archive with a SHA-256 member inventory."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/"MathorCup_A_V4_科研与图表审核交付.zip"
MANIFEST="DELIVERY_MANIFEST.json"
TREES=("evidence","figures","inputs","models","paper","reference","results","v1src","visualization_review")
FILE_TYPES={".bib",".cjs",".csv",".docx",".drawio",".html",".joblib",".jpg",".js",".json",".log",".md",".npz",
            ".pdf",".png",".ps1",".py",".svg",".txt",".xlsx",".xml",".css"}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def inventory():
    paths={p for base in TREES for p in (ROOT/base).rglob("*") if p.is_file()}
    paths.update(p for p in ROOT.iterdir() if p.suffix in {".py",".md",".txt"})
    for p in sorted(paths):
        key=p.relative_to(ROOT)
        if (p.suffix.lower() in FILE_TYPES and not p.name.startswith(("~$","."))
                and not set(key.parts).intersection({"__pycache__","decisions",".git"})):
            yield key.as_posix(),p

def write(target):
    assets={k:{"bytes":p.stat().st_size,"sha256":sha(p.read_bytes())} for k,p in inventory()}
    record={"version":"V4.0","research":"CONDITIONAL READY","visual":"AWAITING_HUMAN_REVIEW",
            "review_manifest_sha256":json.loads((ROOT/"visualization_review/manifest.json").read_text("utf-8"))["digest"],
            "paper":"paper/MathorCup_A_V4_候选研究论文.pdf",
            "entry":"visualization_review/Figure_Review.html","members":assets}
    (ROOT/MANIFEST).write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp=target.with_suffix(".working.zip")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for key in [*assets,MANIFEST]:
            archive.write(ROOT/key,key)
    verify(tmp)
    tmp.replace(target)

def verify(path,extract=None):
    with ZipFile(path) as archive:
        m=json.loads(archive.read(MANIFEST).decode("utf8"))
        expected=m["members"]
        assert archive.testzip() is None
        assert sorted(archive.namelist())==sorted([*expected,MANIFEST])
        for name,metadata in expected.items():
            assert Path(name).as_posix()==name and not Path(name).is_absolute() and ".." not in Path(name).parts
            data=archive.read(name)
            assert len(data)==metadata["bytes"] and sha(data)==metadata["sha256"],name
        if extract:
            if extract.exists():
                raise FileExistsError(extract)
            archive.extractall(extract)
    return {"archive":path.name,"sha256":sha(path.read_bytes()),"size_bytes":path.stat().st_size,"verified_members":len(expected)+1}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--extract",type=Path)
    a=parser.parse_args()
    if not a.verify_only:
        write(ARCHIVE)
    print(json.dumps(verify(ARCHIVE,a.extract),ensure_ascii=False))
if __name__=="__main__":
    main()
