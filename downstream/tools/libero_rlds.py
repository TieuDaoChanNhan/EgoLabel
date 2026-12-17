"""Read a LIBERO RLDS dataset, export frames for labeling, and write a copy with new instructions.

    python downstream/tools/libero_rlds.py export <dataset_dir> <out_dir>
    python downstream/tools/libero_rlds.py write  <dataset_dir> <labels.jsonl> <copy_dir>
    python downstream/tools/libero_rlds.py check  <dataset_dir> <copy_dir> [<labels.jsonl>]
    python downstream/tools/libero_rlds.py merge  <dataset_dir> <copy_dir> <merged_dir>

<dataset_dir> is a version folder such as data/libero/libero_goal_no_noops/1.0.0.

export   writes <out_dir>/frames/<episode_id>/{0..4}.jpg (5 scene-camera frames spread evenly from the first
         to the last step, as `benchmark.label.sample_indices` does for a video segment; JPEG quality 85)
         and <out_dir>/episodes.jsonl (episode_id, source file path, number of steps, original instruction).
         episode_id is `<shard>-<index>`: the episode's position in the dataset files, which is stable.
export-segments  the same per gripper segment: an episode is cut where the gripper command (last action
         value, -1 open / +1 close) changes sign, pieces under 20 steps join a neighbour; writes
         <out_dir>/frames/<episode_id>__<k>/{0..4}.jpg and <out_dir>/segments.jsonl.
write    writes the same files with every step's `language_instruction` of an episode replaced by the
         label given for that episode in labels.jsonl (`{"episode_id": ..., "instruction": ...}`); every
         episode must have a label. All other features and the episode order are unchanged.
merge    writes one dataset holding every episode twice: the files of <dataset_dir> (original instructions)
         followed by the files of <copy_dir> (new instructions), renamed `-of-<2N>`, with
         dataset_info.json listing the episodes of both. Files are copied byte for byte; the copy must
         first pass `check`. Training on it for the same number of steps shows each demonstration with
         each of its two instructions about equally often.
check    compares a copy with the original: every feature of every episode must be equal, except the
         instruction, which must equal the label (or the original instruction if no labels are given).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402

INSTR = "steps/language_instruction"
N_FRAMES, QUALITY = 5, 85


def shards(d: Path) -> list[Path]:
    fs = sorted(d.glob("*.tfrecord-*"))
    if not fs:
        raise SystemExit(f"no tfrecord files in {d}")
    return fs


def episodes(d: Path):
    """Yield (episode_id, tf.train.Example) in file order."""
    for s, f in enumerate(shards(d)):
        for i, raw in enumerate(tf.data.TFRecordDataset(str(f))):
            yield f"{s:02d}-{i:03d}", tf.train.Example.FromString(raw.numpy())


def instruction(ex: tf.train.Example) -> str:
    vals = {v.decode() for v in ex.features.feature[INSTR].bytes_list.value}
    if len(vals) != 1:
        raise ValueError(f"expected one instruction per episode, got {sorted(vals)}")
    return vals.pop()


def sample_indices(n_steps: int, n: int = N_FRAMES) -> list[int]:
    """Same rule as benchmark.label.sample_indices with start 0 and end n_steps - 1."""
    e = max(0, n_steps - 1)
    return [int(round(e * i / (n - 1))) for i in range(n)]


def export(src: Path, out: Path) -> None:
    rows = []
    for eid, ex in episodes(src):
        images = ex.features.feature["steps/observation/image"].bytes_list.value
        d = out / "frames" / eid
        d.mkdir(parents=True, exist_ok=True)
        for k, idx in enumerate(sample_indices(len(images))):
            img = tf.io.decode_image(images[idx], channels=3)
            tf.io.write_file(str(d / f"{k}.jpg"), tf.io.encode_jpeg(img, quality=QUALITY))
        path = ex.features.feature["episode_metadata/file_path"].bytes_list.value[0].decode()
        rows.append({"episode_id": eid, "file_path": path, "n_steps": len(images), "instruction": instruction(ex)})
    with open(out / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"export: {len(rows)} episodes, {len(rows) * N_FRAMES} frames -> {out}")


MIN_SEG = 20  # steps (1 s at 20 Hz); a shorter piece joins the segment before it (the first piece: the one after)


def gripper_cuts(grip: list[float], min_len: int = MIN_SEG) -> list[tuple[int, int]]:
    """Segments [start, end) of an episode, cut where the gripper command (last action value: -1 open,
    +1 close) changes sign. Pieces shorter than min_len steps are joined to a neighbour."""
    n = len(grip)
    bounds = [0] + [t for t in range(1, n) if (grip[t] > 0) != (grip[t - 1] > 0)] + [n]
    segs = [[a, b] for a, b in zip(bounds, bounds[1:])]
    i = 0
    while len(segs) > 1 and i < len(segs):
        if segs[i][1] - segs[i][0] < min_len:
            if i == 0:
                segs[1][0] = segs[0][0]
            else:
                segs[i - 1][1] = segs[i][1]
            del segs[i]
            i = 0
        else:
            i += 1
    return [(a, b) for a, b in segs]


def export_segments(src: Path, out: Path) -> None:
    """Like export, per gripper segment: <out>/frames/<episode_id>__<k>/{0..4}.jpg and <out>/segments.jsonl
    (episode_id, k, start, end, instruction)."""
    rows = []
    for eid, ex in episodes(src):
        f = ex.features.feature
        images = f["steps/observation/image"].bytes_list.value
        act = f["steps/action"].float_list.value
        dim = len(act) // len(images)
        grip = [act[t * dim + dim - 1] for t in range(len(images))]
        for k, (a, b) in enumerate(gripper_cuts(grip)):
            d = out / "frames" / f"{eid}__{k}"
            d.mkdir(parents=True, exist_ok=True)
            for j, idx in enumerate(sample_indices(b - a)):
                img = tf.io.decode_image(images[a + idx], channels=3)
                tf.io.write_file(str(d / f"{j}.jpg"), tf.io.encode_jpeg(img, quality=QUALITY))
            rows.append({"episode_id": eid, "k": k, "start": a, "end": b, "n_steps": len(images), "instruction": instruction(ex)})
    with open(out / "segments.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"export-segments: {len({r['episode_id'] for r in rows})} episodes, {len(rows)} segments -> {out}")


def read_labels(path: Path) -> dict[str, str]:
    labels = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            labels[r["episode_id"]] = r["instruction"].strip()
    if any(not v for v in labels.values()):
        raise SystemExit("empty label in " + str(path))
    return labels


def write(src: Path, labels_path: Path, dst: Path) -> None:
    labels = read_labels(labels_path)
    dst.mkdir(parents=True, exist_ok=False)
    n = 0
    for s, f in enumerate(shards(src)):
        with tf.io.TFRecordWriter(str(dst / f.name)) as w:
            for i, raw in enumerate(tf.data.TFRecordDataset(str(f))):
                eid = f"{s:02d}-{i:03d}"
                if eid not in labels:
                    raise SystemExit(f"no label for episode {eid}")
                ex = tf.train.Example.FromString(raw.numpy())
                feat = ex.features.feature[INSTR].bytes_list
                k = len(feat.value)
                del feat.value[:]
                feat.value.extend([labels[eid].encode()] * k)
                w.write(ex.SerializeToString())
                n += 1
    for name in ("dataset_info.json", "features.json"):
        shutil.copy2(src / name, dst / name)
    extra = set(labels) - {f"{s:02d}-{i:03d}" for s, f in enumerate(shards(src))
                           for i in range(sum(1 for _ in tf.data.TFRecordDataset(str(f))))}
    if extra:
        raise SystemExit(f"labels for unknown episodes: {sorted(extra)[:5]}")
    print(f"write: {n} episodes -> {dst}")


def check(src: Path, dst: Path, labels_path: Path | None) -> bool:
    labels = read_labels(labels_path) if labels_path else None
    if [f.name for f in shards(src)] != [f.name for f in shards(dst)]:
        print("check: file names differ")
        return False
    bad, n, same_bytes = [], 0, True
    for s, (fa, fb) in enumerate(zip(shards(src), shards(dst))):
        ra, rb = list(tf.data.TFRecordDataset(str(fa))), list(tf.data.TFRecordDataset(str(fb)))
        if len(ra) != len(rb):
            print(f"check: {fa.name} has {len(ra)} episodes, copy has {len(rb)}")
            return False
        for i, (a, b) in enumerate(zip(ra, rb)):
            eid, n = f"{s:02d}-{i:03d}", n + 1
            same_bytes &= a.numpy() == b.numpy()
            ea, eb = tf.train.Example.FromString(a.numpy()), tf.train.Example.FromString(b.numpy())
            want = labels[eid] if labels else instruction(ea)
            if instruction(eb) != want or len(eb.features.feature[INSTR].bytes_list.value) != \
                    len(ea.features.feature[INSTR].bytes_list.value):
                bad.append((eid, "instruction"))
            for key in set(ea.features.feature) | set(eb.features.feature):
                if key != INSTR and ea.features.feature[key] != eb.features.feature[key]:
                    bad.append((eid, key))
    for name in ("dataset_info.json", "features.json"):
        if (src / name).read_bytes() != (dst / name).read_bytes():
            bad.append(("-", name))
    print(f"check: {n} episodes, {len(bad)} differences, byte-identical records: {same_bytes}")
    for b in bad[:10]:
        print("  differs:", *b)
    return not bad


def merge(src: Path, copy: Path, dst: Path) -> None:
    a, b = shards(src), shards(copy)
    if [f.name for f in a] != [f.name for f in b]:
        raise SystemExit("the two datasets have different files")
    if (src / "features.json").read_bytes() != (copy / "features.json").read_bytes():
        raise SystemExit("features.json differs")
    info = json.loads((src / "dataset_info.json").read_text())
    (split,) = [x for x in info["splits"] if x["name"] == "train"]
    lengths = split["shardLengths"]
    if len(lengths) != len(a):
        raise SystemExit("dataset_info.json does not match the files")
    dst.mkdir(parents=True, exist_ok=False)
    total, n = len(a) * 2, 0
    prefix = a[0].name.split(".tfrecord-")[0]
    for k, f in enumerate(a + b):
        out = dst / f"{prefix}.tfrecord-{k:05d}-of-{total:05d}"
        shutil.copyfile(f, out)
        if out.read_bytes() != f.read_bytes():
            raise SystemExit(f"copy of {f} differs")
        n += sum(1 for _ in tf.data.TFRecordDataset(str(out)))
    split["shardLengths"] = lengths + lengths
    split["numBytes"] = str(sum(f.stat().st_size for f in dst.glob("*.tfrecord-*")))
    (dst / "dataset_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy2(src / "features.json", dst / "features.json")
    if n != 2 * sum(int(x) for x in lengths):
        raise SystemExit(f"merged {n} episodes, expected {2 * sum(int(x) for x in lengths)}")
    print(f"merge: {n} episodes ({n // 2} x 2) in {total} files -> {dst}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export"); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p = sub.add_parser("export-segments"); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p = sub.add_parser("write"); p.add_argument("src", type=Path); p.add_argument("labels", type=Path); p.add_argument("dst", type=Path)
    p = sub.add_parser("check"); p.add_argument("src", type=Path); p.add_argument("dst", type=Path); p.add_argument("labels", type=Path, nargs="?")
    p = sub.add_parser("merge"); p.add_argument("src", type=Path); p.add_argument("copy", type=Path); p.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.src, a.out)
    elif a.cmd == "export-segments":
        export_segments(a.src, a.out)
    elif a.cmd == "write":
        write(a.src, a.labels, a.dst)
    elif a.cmd == "merge":
        merge(a.src, a.copy, a.dst)
    else:
        return 0 if check(a.src, a.dst, a.labels) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
