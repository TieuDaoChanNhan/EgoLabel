"""RoboCerebra demos -> RLDS (the libero_10_no_noops layout VLA-Adapter reads), one episode per annotated step.

Each demo is replayed state by state in the simulator (one variant: the scene as shipped), no-op frames dropped as in
their regenerate script. Training images are rotated 180 degrees (LIBERO convention, the eval does the same).
Also writes, per episode, 5 upright frames for the labeler and one row of index.jsonl (episode id = file order).
Usage: rc_convert.py OUT [--limit N]
"""
import argparse, io, json, os, pathlib, re, sys
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import h5py, numpy as np
from PIL import Image
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import robosuite.utils.transform_utils as T
from robosuite import load_controller_config
from libero.libero.envs import TASK_MAPPING
import libero.libero.envs.bddl_utils as BDDLUtils

HOME = pathlib.Path.home(); DATA = HOME / "rc/data"; SHARDS = 16
ap = argparse.ArgumentParser(); ap.add_argument("out", type=pathlib.Path); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args(); OUT = args.out; FR = OUT / "frames"; RL = OUT / "rlds/libero_10_no_noops/1.0.0"
RL.mkdir(parents=True, exist_ok=True); FR.mkdir(parents=True, exist_ok=True)

def is_noop(a, prev):
    return np.linalg.norm(a[:-1]) < 1e-4 and (prev is None or a[-1] == prev[-1])

def jpg(x):
    b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=95); return b.getvalue()

F = lambda v: tf.train.Feature(float_list=tf.train.FloatList(value=np.asarray(v, np.float32).ravel()))
I = lambda v: tf.train.Feature(int64_list=tf.train.Int64List(value=np.asarray(v, np.int64).ravel()))
B = lambda v: tf.train.Feature(bytes_list=tf.train.BytesList(value=v))

cases = [c for v in json.load(open(DATA / "sample100.json"))["cases"].values() for c in v]
cases = [c for c in cases if list((DATA / c).glob("*.hdf5")) and list((DATA / c).glob("*.bddl"))]
if args.limit:
    cases = cases[:args.limit]
n_eps = 0
writers = [tf.io.TFRecordWriter(str(RL / f"libero_10-train.tfrecord-{s:05d}-of-{SHARDS:05d}")) for s in range(SHARDS)]
counts = [0] * SHARDS
index = open(OUT / "index.jsonl", "w")
ok_cases = []
for ci, c in enumerate(cases):
    d = DATA / c; bddl = str(next(d.glob("*.bddl")))
    text = next(d.glob("task_description*.txt")).read_text(encoding="utf-8")
    steps = [(m.group(1).strip(), int(m.group(2))) for m in re.finditer(r"Step:\s*(.+?)\s*\n\s*\[\s*\d+\s*,\s*(\d+)\s*\]", text)]
    task = json.load(open(d / "task_description.json"))["high_level_instruction"]
    with h5py.File(next(d.glob("*.hdf5"))) as f:
        demo = f["data"][sorted(f["data"].keys())[0]]; states, actions = demo["states"][()], demo["actions"][()]
    info = BDDLUtils.get_problem_info(bddl)
    try:
        env = TASK_MAPPING[info["problem_name"]](bddl_file_name=bddl, robots=["Panda"],
            controller_configs=load_controller_config(default_controller="OSC_POSE"), has_renderer=False,
            has_offscreen_renderer=True, camera_names=["agentview", "robot0_eye_in_hand"], ignore_done=True,
            use_camera_obs=True, camera_heights=256, camera_widths=256, control_freq=20)
        env.reset()
        for sn in ("gripper0_grip_site_cylinder", "gripper0_grip_site"):
            if sn in env.sim.model.site_names:
                env.sim.model.site_rgba[env.sim.model.site_name2id(sn)][3] = 0.0
        keep, prev = [], None
        for i, a in enumerate(actions):
            if not is_noop(a, prev):
                keep.append(i)
            prev = a
        p = 0
        for k, (desc, end) in enumerate(steps):
            q = int(np.searchsorted(keep, end, "right")); idx = keep[p:q]; p = q
            if len(idx) < 2:
                print(f"RC|skip short step {c} #{k} len={len(idx)}", flush=True); continue
            img, wri, st, js, up = [], [], [], [], {}
            want = [int(round((len(idx) - 1) * j / 4)) for j in range(5)]
            for n, i in enumerate(idx):
                env.sim.set_state_from_flattened(states[i]); env.sim.forward(); env._post_process()
                env._update_observables(force=True); o = env._get_observations()
                a_img = o["agentview_image"]
                img.append(jpg(np.ascontiguousarray(a_img[::-1, ::-1])))
                wri.append(jpg(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1])))
                if n in want:
                    up[n] = np.ascontiguousarray(a_img[::-1])
                st.append(np.concatenate([o["robot0_eef_pos"], T.quat2axisangle(o["robot0_eef_quat"].copy()), o["robot0_gripper_qpos"]]))
                js.append(o["robot0_joint_pos"].copy())
            L = len(idx); s = n_eps % SHARDS; eid = f"{s:02d}-{counts[s]:03d}"
            feat = {"steps/action": F(actions[idx]), "steps/observation/image": B(img), "steps/observation/wrist_image": B(wri),
                    "steps/observation/state": F(st), "steps/observation/joint_state": F(js),
                    "steps/language_instruction": B([desc.encode()] * L), "steps/is_first": I([1] + [0] * (L - 1)),
                    "steps/is_last": I([0] * (L - 1) + [1]), "steps/is_terminal": I([0] * (L - 1) + [1]),
                    "steps/reward": F([0] * (L - 1) + [1]), "steps/discount": F([1] * L),
                    "episode_metadata/file_path": B([f"{c}#{k}".encode()])}
            writers[s].write(tf.train.Example(features=tf.train.Features(feature=feat)).SerializeToString())
            (FR / eid).mkdir(exist_ok=True)
            for j, n in enumerate(want):
                Image.fromarray(up[n]).save(FR / eid / f"{j}.jpg", quality=85)
            index.write(json.dumps({"episode_id": eid, "case": c, "k": k, "task": task, "instruction": desc, "n": L}) + "\n")
            counts[s] += 1; n_eps += 1
        env.sim.set_state_from_flattened(states[-1]); env.sim.forward()
        ok_cases.append(bool(all(env._eval_predicate(g) for g in env.parsed_problem["goal_state"])))
        env.close()
        print(f"RC|{ci+1}/{len(cases)} {c.split('/')[-2]}/{c.split('/')[-1]} steps={len(steps)} episodes={n_eps} success_at_end={ok_cases[-1]}", flush=True)
    except Exception as e:
        print(f"RC|FAIL {c}: {type(e).__name__}: {str(e)[:200]}", flush=True)
for w in writers:
    w.close()
index.close()
goal = HOME / "downstream/data/libero/libero_goal_no_noops/1.0.0"
info = json.loads((goal / "dataset_info.json").read_text())
info["name"] = "libero_10"
(split,) = [x for x in info["splits"] if x["name"] == "train"]
split["shardLengths"] = [str(n) for n in counts]
split["numBytes"] = str(sum(p.stat().st_size for p in RL.glob("*.tfrecord-*")))
(RL / "dataset_info.json").write_text(json.dumps(info, indent=2))
(RL / "features.json").write_bytes((goal / "features.json").read_bytes())
print(f"RC|done episodes={n_eps} cases={len(ok_cases)}/{len(cases)} success_at_end={sum(ok_cases)}/{len(ok_cases)}", flush=True)
