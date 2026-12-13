"""Download public checkpoint bytes from the published revision with SHA-256 verification."""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRIES = {
    "icl": ("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt"),
    "pfn": ("Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier.ckpt"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=ENTRIES)
    tag = ap.parse_args().model
    repo, name = ENTRIES[tag]
    out = ROOT / "weights"
    out.mkdir(exist_ok=True)
    record = ROOT / "evidence" / f"checkpoint_{tag}.json"
    existing = json.loads(record.read_text("utf-8")) if record.exists() else {}
    if existing and (out/name).is_file():
        with (out/name).open("rb") as source:
            if hashlib.file_digest(source,"sha256").hexdigest()==existing["sha256"]:
                print("Verified local checkpoint",name,flush=True)
                return
    revision = existing.get("revision", "main")
    cached = ROOT / "evidence" / f"{tag}_remote.json"
    if cached.is_file() and revision == "main":
        meta = json.loads(cached.read_text("utf-8-sig"))
    else:
        meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true",timeout=35))
    row = next(e for e in meta["siblings"] if e["rfilename"] == name)
    expected = row["lfs"]["sha256"]
    url = f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{name}"
    path = out / name
    for attempt in range(3):
        try:
            if not path.exists():
                pending = path.with_suffix(".partial")
                with urllib.request.urlopen(url+"?download=true",timeout=90) as resp, pending.open("wb") as stream:
                    shutil.copyfileobj(resp,stream,1024*1024)
                with pending.open("rb") as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                        raise ValueError("checkpoint integrity mismatch")
                os.replace(pending,path)
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest() == expected
            metaout = {"repo":repo,"revision":meta["sha"],"file":name,"sha256":expected,"bytes":path.stat().st_size,
                       "download":url,"model_card":"https://huggingface.co/"+repo,"gated":meta.get("gated")}
            record.write_text(json.dumps(metaout, indent=2),encoding="utf-8")
            print(metaout, flush=True)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3*(attempt+1))

if __name__ == "__main__":
    main()
