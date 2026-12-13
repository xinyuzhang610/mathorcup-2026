
"""Prepare a research workspace from the extracted submission package."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = "autonomous_solution_v4"


def prepare(out, official=None):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new workspace folder: {out}")
    layout = json.loads((PACKAGE / "src/workspace_layout.json").read_text("utf8"))
    hashes = json.loads((PACKAGE / "data/input_metadata/BUNDLED_SHA256.json").read_text("utf8"))
    official_paths = {}
    if official is not None:
        official = Path(official).resolve()
        for name, expected in hashes.items():
            path = Path(name)
            if path.parts[0] != "official":
                continue
            source = official.joinpath(*path.parts[1:])
            if not source.is_file():
                raise FileNotFoundError(source)
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"Official file hash differs: {source}")
            official_paths[name] = source
    out.mkdir(parents=True)
    for name, target_relative in layout.items():
        target = out / target_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PACKAGE / name, target)
    for name, source in official_paths.items():
        target = out / WORKSPACE / "inputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return out / WORKSPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PACKAGE / "reproduction_work")
    parser.add_argument("--official", type=Path, help="Official A folder containing the problem PDF and 附件/")
    args = parser.parse_args()
    print(prepare(args.out, args.official))


if __name__ == "__main__":
    main()

