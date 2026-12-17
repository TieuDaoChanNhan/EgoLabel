"""Survey a Galaxea dataset on the Hugging Face Hub before writing its segment extractor.

    python distill/analysis/galaxea_survey.py --repo OpenGalaxea/Galaxea-Open-World-Dataset \
        --out /data/work/data/galaxea_survey.json

Lists the repository's files (counts and sizes by top-level folder and extension), downloads only
small metadata files (`meta/*.json`, `meta/*.jsonl`, README, at most a few MB in total) and prints
their keys and a few example rows, so that the format of the subtask annotations (field names,
timestamps, label text) can be read off. No video is downloaded. The dataset is gated: log in
with `hf auth login` first.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="OpenGalaxea/Galaxea-Open-World-Dataset")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-meta-mb", type=float, default=20.0)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(args.repo, revision=args.revision, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    by_top: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_ext: Counter = Counter()
    for name, size in files:
        top = name.split("/")[0]
        by_top[top][0] += 1
        by_top[top][1] += size
        by_ext[Path(name).suffix or "(none)"] += 1

    report = {
        "repo": args.repo,
        "revision": info.sha,
        "gated": info.gated,
        "card_license": (info.card_data or {}).get("license") if info.card_data else None,
        "n_files": len(files),
        "total_gb": round(sum(s for _, s in files) / 1e9, 2),
        "by_top_folder": {k: {"files": v[0], "gb": round(v[1] / 1e9, 3)} for k, v in sorted(by_top.items())},
        "by_extension": dict(by_ext.most_common()),
        "meta_files": {},
    }

    small = [(n, s) for n, s in files
             if (n.startswith("meta/") or "/meta/" in n or n.lower().startswith("readme"))
             and n.endswith((".json", ".jsonl", ".md"))]
    budget = args.max_meta_mb * 1e6
    for name, size in sorted(small, key=lambda x: x[1]):
        if size > budget:
            report["meta_files"][name] = {"skipped_bytes": size}
            continue
        budget -= size
        path = hf_hub_download(args.repo, name, repo_type="dataset", revision=info.sha)
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        entry: dict = {"bytes": size}
        if name.endswith(".jsonl"):
            rows = [json.loads(l) for l in text.splitlines()[:5] if l.strip()]
            entry["n_lines"] = text.count("\n")
            entry["keys"] = sorted({k for r in rows for k in r})
            entry["examples"] = rows[:3]
        elif name.endswith(".json"):
            try:
                obj = json.loads(text)
                entry["keys"] = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
                entry["head"] = json.dumps(obj, indent=1)[:3000]
            except json.JSONDecodeError:
                entry["head"] = text[:2000]
        else:
            entry["head"] = text[:4000]
        report["meta_files"][name] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("repo", "revision", "gated", "n_files", "total_gb", "by_top_folder")}, indent=2))
    print("meta files:", list(report["meta_files"])[:40])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
