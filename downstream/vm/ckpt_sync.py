"""Copy VLA-Adapter checkpoints to the project bucket while training runs, and free the local disk.

    python downstream/vm/ckpt_sync.py <run_root_dir> <run_name> [--keep 0] [--until-file <path>]

Every finished checkpoint folder (`<run_dir>--<step>_chkpt`) is uploaded to
`downstream/runs/<run_name>/<folder>/` in the bucket. A folder counts as finished when no file in it
changed for 5 minutes. After the bucket copy is checked (same file names and sizes), local copies are
deleted except the newest `--keep` ones (default 0: a 32 GB GPU VM has room for about two checkpoints while
training writes the next one). Checkpoints uploaded after training has ended are kept. The loop ends when `--until-file` exists (the training script
writes it on exit) and every folder has been uploaded. Credentials come from ~/.egolabel-runs.env
(S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY, BUCKET) and are never printed.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

ENV_FILE = Path.home() / ".egolabel-runs.env"
STABLE_S = 300


def load_env() -> dict[str, str]:
    env = {}
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.removeprefix("export ").split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    missing = {"S3_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY", "BUCKET"} - set(env)
    if missing:
        raise SystemExit(f"{ENV_FILE} lacks {sorted(missing)}")
    return env


def step_of(d: Path) -> int:
    m = re.search(r"--(\d+)_chkpt$", d.name)
    return int(m.group(1)) if m else -1


def finished(d: Path) -> bool:
    files = [p for p in d.rglob("*") if p.is_file()]
    return bool(files) and time.time() - max(p.stat().st_mtime for p in files) > STABLE_S


def remote_sizes(s3, bucket: str, prefix: str) -> dict[str, int]:
    out = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            out[o["Key"]] = o["Size"]
    return out


def upload(s3, bucket: str, d: Path, prefix: str) -> bool:
    files = sorted(p for p in d.rglob("*") if p.is_file())
    have = remote_sizes(s3, bucket, prefix)
    for p in files:
        k = f"{prefix}{p.relative_to(d).as_posix()}"
        if have.get(k) != p.stat().st_size:
            s3.upload_file(str(p), bucket, k)
    have = remote_sizes(s3, bucket, prefix)
    return all(have.get(f"{prefix}{p.relative_to(d).as_posix()}") == p.stat().st_size for p in files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_root", type=Path)
    ap.add_argument("run_name")
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--until-file", type=Path)
    ap.add_argument("--every", type=int, default=120)
    args = ap.parse_args()

    import boto3
    from botocore.config import Config

    env = load_env()
    s3 = boto3.client("s3", endpoint_url=env["S3_ENDPOINT"], aws_access_key_id=env["S3_ACCESS_KEY"],
                      aws_secret_access_key=env["S3_SECRET_KEY"], config=Config(s3={"addressing_style": "path"}))
    bucket, done = env["BUCKET"], set()
    while True:
        ended = args.until_file is not None and args.until_file.exists()
        dirs = sorted((d for d in args.run_root.glob("*_chkpt") if d.is_dir()), key=step_of)
        for d in dirs:
            if d.name in done or not (finished(d) or ended):
                continue
            prefix = f"downstream/runs/{args.run_name}/{d.name}/"
            if upload(s3, bucket, d, prefix):
                done.add(d.name)
                print(f"{time.strftime('%H:%M:%S')} SYNC|uploaded {d.name}", flush=True)
            else:
                print(f"{time.strftime('%H:%M:%S')} SYNC|size check failed for {d.name}, will retry", flush=True)
        # Once training has ended the disk is no longer filling up: the last checkpoint stays for the evaluation.
        for d in ([] if ended else [d for d in dirs if d.name in done][:-args.keep or None]):
            shutil.rmtree(d)
            print(f"{time.strftime('%H:%M:%S')} SYNC|deleted local {d.name}", flush=True)
        if ended and all(d.name in done for d in dirs):
            print("SYNC|done", flush=True)
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
