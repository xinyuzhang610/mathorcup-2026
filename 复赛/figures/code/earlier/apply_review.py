"""Build a separate paper-figure set from an explicit, hash-bound local review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

VIZ = Path(__file__).resolve().parent
ROOT = VIZ.parent
EXTENSIONS = ("png", "svg", "pdf")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def checked_path(item):
    source = (VIZ / item["path"]).resolve(strict=True)
    if not source.is_relative_to(VIZ) or sha(source) != item["sha256"]:
        raise ValueError(f"图表文件与清单不符：{item['path']}")
    return source

def apply(out, packet=None, rollback=False):
    if not rollback and (not packet or packet.get("confirmed") is not True):
        raise ValueError("审核草稿不能用于论文定稿。")
    m = read(VIZ/"manifest.json")
    fingerprint = m.pop("digest")
    expected = hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if fingerprint != expected:
        raise ValueError("图表清单哈希校验失败。")
    ids = {r["id"] for r in m["figures"]}
    options = {}
    if not rollback:
        options = packet.get("figures")
        if packet.get("schema")!=1 or packet.get("manifest_sha256")!=fingerprint or not isinstance(options,dict) or set(options)!=ids:
            raise ValueError("审核文件和当前图表清单不匹配。")
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"目标目录已存在：{out}")
    adoption = {}
    transfers = []
    for spec in m["figures"]:
        fid = spec["id"]
        variant = "A"
        state = options.get(fid,{"status":"pending","note":"","variant":None})
        status = state.get("status")
        note = state.get("note")
        chosen = state.get("variant")
        if status not in ("pending","A","B","other","changes") or not isinstance(note,str):
            raise ValueError(f"{fid} 的审核状态或意见无效。")
        if status in ("A","B","other"):
            if ((status in ("A","B") and chosen != status) or
                (status=="other" and chosen in (None,"A","B")) or
                not spec["versions"].get(chosen,{}).get("eligible")):
                raise ValueError(f"{fid} 的选择不属于可采用候选。")
            variant = chosen
        elif chosen is not None:
            raise ValueError(f"{fid} 未确认，但指定了候选。")
        data = spec["data"]
        checked_path({"path":data["file"],"sha256":data["sha256"]})
        files = spec["versions"][variant]["files"]
        digests = {k:files[k]["sha256"] for k in EXTENSIONS}
        if not rollback and (state.get("data_sha256")!=data["sha256"] or
                (status in ("A","B","other") and state.get("files")!=digests)):
            raise ValueError(f"{fid} 的图表或数据哈希与审核文件不同。")
        for ext in EXTENSIONS:
            transfers.append((checked_path(files[ext]),f"{fid}.{ext}"))
        adoption[fid] = dict(variant=variant,status=status,note=note,files=digests,data_sha256=data["sha256"])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".review-") as temp:
        stage = Path(temp)/"figures"
        stage.mkdir()
        for source,name in transfers:
            shutil.copy2(source,stage/name)
        adopted = {"state":"BASELINE_ROLLBACK" if rollback else "USER_CONFIRMED",
                   "manifest_sha256":fingerprint,"figures":adoption}
        (stage/"adoption.json").write_text(json.dumps(adopted,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        stage.rename(out)
    return adoption

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--review",type=Path)
    mode.add_argument("--rollback",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--build",action="store_true",help="Build Word and PDF in a separate paper subdirectory")
    a = parser.parse_args()
    result = apply(a.out,read(a.review) if a.review else None,a.rollback)
    print(f"{len(result)} 组图。共采用 {sum(v['variant']!='A' for v in result.values())} 组新版本。")
    if a.build:
        out = a.out.resolve()/"paper"
        stem = "MathorCup_A_V4_候选研究论文" if a.rollback else "MathorCup_A_V4_审核研究论文"
        command = [sys.executable,"-B",str(ROOT/"paper/build.py"),"--figures",str(a.out.resolve()),"--out",str(out),"--stem",stem]
        if not a.rollback:
            command.append("--reviewed")
        subprocess.run(command,check=True)
        powershell = shutil.which("pwsh.exe") or shutil.which("powershell.exe")
        if not powershell or os.name!="nt":
            raise RuntimeError("Word 版已生成；PDF 导出要求 Windows 上可用的 Microsoft Word。")
        subprocess.run([powershell,"-NoProfile","-File",str(ROOT/"paper/render_word.ps1"),
                        "-Folder",str(out),"-Stem",stem],check=True)

if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError) as error:
        sys.exit(str(error))
