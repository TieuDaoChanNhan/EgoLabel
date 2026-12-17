"""results/teacher_val.json from the committed result files of branch teacher-val."""
import json,subprocess,pathlib
ref="origin/teacher-val"; D="benchmark/results/teacher-val"
def show(p):
    r=subprocess.run(["git","show",f"{ref}:{D}/{p}"],capture_output=True)
    return r.stdout.decode("utf-8") if r.returncode==0 else None
runs={"neon_medium":"hosted/gemini-4-neon-medium","neon_high":"hosted/gemini-4-neon-high","astra_high":"hosted/gpt-6.2-astra-high",
      "astra_xhigh":"hosted/gpt-6.2-astra-xhigh","astra_medium":"hosted/gpt-6.2-astra-medium","flash38":"hosted/gemini-3.8-flash-medium",
      "qwen38":"open/qwen3.8-27b-on","qwen36":"open/qwen3.6-27b-off"}
out={"source":f"branch teacher-val @ {subprocess.run(['git','rev-parse','--short',ref],capture_output=True,text=True).stdout.strip()}","runs":{}}
for k,p in runs.items():
    s=json.loads(show(p+"/score_gemini-3.6-flash.json"))
    c=show(p+"/preds.costs.jsonl")
    if c and k!="qwen38" and k!="qwen36":
        rows=[json.loads(l) for l in c.splitlines() if l.strip()]
        key=next(x for x in ("cost_usd","usd","cost") if x in rows[0]) if any(x in rows[0] for x in ("cost_usd","usd","cost")) else None
        if key is None: print("cost keys",k,rows[0]); cost=None
        else: cost=sum(r.get(key) or 0 for r in rows)
    else: cost=None
    out["runs"][k]={"score":s["subset_avg"],"ci95":s["subset_avg_ci95"],"subsets":{n:v["acc"] for n,v in s["per_subset"].items()},"n":s["n"],"cost_usd":cost,"judge":s["judge_model"]}
d=json.loads(show("compare/gpt-6.2-astra-high_vs_gemini-4-neon-medium.json"))
out["astra_high_minus_neon_medium"]={"diff":d["diff_subset_avg"],"ci95":d["bootstrap"]["subset_avg"]["ci95"]}
(pathlib.Path(__file__).resolve().parent/"results"/"teacher_val.json").write_text(json.dumps(out,indent=1)+"\n",encoding="utf-8")
for k,v in out["runs"].items(): print(k,round(100*v["score"],1),{n:round(100*a,1) for n,a in v["subsets"].items()},v["cost_usd"])
print(out["astra_high_minus_neon_medium"])
