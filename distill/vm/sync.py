"""Mirror pipeline folders between a VM and the egolabel-runs bucket, so outputs survive the VM.

    python distill/vm/sync.py up /data/work/data/frames         # local -> bucket (distill/<path below /data/work>)
    python distill/vm/sync.py down data/frames                   # bucket -> /data/work/data/frames
    python distill/vm/sync.py up /data/work/round1 --watch 300   # repeat while a job runs
    python distill/vm/sync.py ls data                            # list what the bucket holds
    python distill/vm/sync.py verify /data/work/round1           # exit 1 unless every local file is in the bucket

Every path below the work root (/data/work, or --root) maps to the same path below the bucket
prefix `distill/`. A file is uploaded or downloaded only if the other side has no copy of the same
size, so the script can be run again and again. Credentials come from ~/.egolabel-runs.env
(S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY, BUCKET) and are never printed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

ENV_FILE = Path.home() / ".egolabel-runs.env"
PREFIX = "distill"


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        env[key.strip()] = value.strip().strip("'\"")
    missing = {"S3_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY", "BUCKET"} - set(env)
    if missing:
        raise SystemExit(f"{path} lacks {sorted(missing)}")
    return env


def client(env: dict[str, str]):
    import boto3
    from botocore.config import Config

    return boto3.client("s3", endpoint_url=env["S3_ENDPOINT"], aws_access_key_id=env["S3_ACCESS_KEY"],
                        aws_secret_access_key=env["S3_SECRET_KEY"], config=Config(s3={"addressing_style": "path"}))


def key_for(path: Path, root: Path) -> str:
    return f"{PREFIX}/{path.resolve().relative_to(root.resolve()).as_posix()}"


def remote_sizes(s3, bucket: str, prefix: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            sizes[obj["Key"]] = obj["Size"]
    return sizes


def up(s3, bucket: str, local: Path, root: Path) -> int:
    files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
    have = remote_sizes(s3, bucket, key_for(local, root))
    n = 0
    for p in files:
        k = key_for(p, root)
        if have.get(k) != p.stat().st_size:
            s3.upload_file(str(p), bucket, k)
            n += 1
    print(f"{time.strftime('%H:%M:%S')} up {local}: {n} of {len(files)} file(s) uploaded", flush=True)
    return n


def down(s3, bucket: str, rel: str, root: Path) -> int:
    prefix = f"{PREFIX}/{rel.strip('/')}"
    have = remote_sizes(s3, bucket, prefix)
    n = 0
    for k, size in sorted(have.items()):
        p = root / k[len(PREFIX) + 1:]
        if p.is_file() and p.stat().st_size == size:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(p))
        n += 1
    print(f"{time.strftime('%H:%M:%S')} down {rel}: {n} of {len(have)} file(s) downloaded", flush=True)
    return n


def verify(s3, bucket: str, local: Path, root: Path) -> bool:
    files = sorted(p for p in local.rglob("*") if p.is_file()) if local.is_dir() else []
    have = remote_sizes(s3, bucket, key_for(local, root))
    missing = [p for p in files if have.get(key_for(p, root)) != p.stat().st_size]
    print(f"verify {local}: {len(files)} local file(s), {len(missing)} not in bucket")
    return local.is_dir() and not missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["up", "down", "ls", "verify"])
    ap.add_argument("path")
    ap.add_argument("--root", type=Path, default=Path("/data/work"))
    ap.add_argument("--watch", type=int, default=0, help="with up: repeat every N seconds")
    args = ap.parse_args()

    env = load_env()
    s3, bucket = client(env), env["BUCKET"]
    if args.command == "up":
        local = Path(args.path)
        while True:
            up(s3, bucket, local, args.root)
            if not args.watch:
                return 0
            time.sleep(args.watch)
    if args.command == "down":
        down(s3, bucket, args.path, args.root)
        return 0
    if args.command == "ls":
        have = remote_sizes(s3, bucket, f"{PREFIX}/{args.path.strip('/')}")
        total = sum(have.values())
        print(f"{len(have)} file(s), {total / 1e9:.2f} GB under {PREFIX}/{args.path}")
        return 0
    return 0 if verify(s3, bucket, Path(args.path), args.root) else 1


if __name__ == "__main__":
    raise SystemExit(main())
