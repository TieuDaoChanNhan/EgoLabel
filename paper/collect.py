"""Copy every result file listed in sources.json into results/, and write results/MANIFEST.json with the origin
(path, and commit for files of another branch) and sha256 of each copy. Run from anywhere inside the repository:

    python paper/collect.py

The copies are committed with the paper, so the numbers can be rebuilt without the other branches;
MANIFEST.json says where each copy came from, so it can be checked against the branch it came from.
"""

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True).stdout


def main() -> None:
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))["files"]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    manifest = {}
    for s in sources:
        if s.get("status") == "pending":
            manifest[s["key"]] = {"status": "pending", "note": s["note"]}
            continue
        if "local" in s:  # a file committed on this branch
            data = (ROOT / s["local"]).read_bytes().replace(b"\r\n", b"\n")
            origin = {"path": s["local"]}
        else:
            commit = git("rev-parse", s["ref"]).decode().strip()
            data = git("show", f"{commit}:{s['path']}")
            origin = {"ref": s["ref"], "commit": commit, "path": s["path"]}
        (out / f"{s['key']}.json").write_bytes(data)
        manifest[s["key"]] = {**origin, "sha256": hashlib.sha256(data).hexdigest()}
        print(f"COLLECT|{s['key']}|{origin['path']}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    n = sum(1 for m in manifest.values() if m.get("status") == "pending")
    print(f"COLLECT|done, {len(manifest) - n} files, {n} pending")


if __name__ == "__main__":
    main()
