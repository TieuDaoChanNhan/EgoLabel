# Download a seeded sample of 100 RoboCerebra training cases (proportional over the three scenes) and the 60 test cases.
import json, random, pathlib, time
from huggingface_hub import HfApi, snapshot_download
R = "qiukingballball/RoboCerebra"; OUT = pathlib.Path.home() / "rc/data"
api = HfApi(); rng = random.Random(0); pick = {}
for scene, n in (("coffee_table", 80), ("kitchen_table", 13), ("study_table", 7)):
    dirs = sorted(x.path for x in api.list_repo_tree(R, f"RoboCerebra_trainset/{scene}", repo_type="dataset") if not hasattr(x, "size"))
    pick[scene] = sorted(rng.sample(dirs, n)); print("RC|", scene, len(dirs), "cases, picked", n, flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "sample100.json").write_text(json.dumps({"seed": 0, "cases": pick}, indent=1))
pats = [f"{c}/*" for v in pick.values() for c in v] + ["RoboCerebraBench/*"]
for attempt in range(20):
    try:
        t = time.time()
        snapshot_download(R, repo_type="dataset", local_dir=str(OUT), allow_patterns=pats, max_workers=8)
        print("RC|download done in", int(time.time() - t), "s", flush=True); break
    except Exception as e:
        print("RC|retry", attempt, str(e)[:200], flush=True); time.sleep(120)
