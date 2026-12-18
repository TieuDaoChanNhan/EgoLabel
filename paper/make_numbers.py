"""Write numbers.tex (one LaTeX macro per number) and tables/*.tex from results/*.json. No number in the paper is
typed by hand: main.tex uses only these macros and tables. A result that is not committed yet prints as [pending].

    python paper-egolabel2/collect.py        # copy the result files from their branches
    python paper-egolabel2/make_numbers.py   # rebuild numbers.tex and tables/
"""

import datetime
import gzip
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
PENDING = r"\pending{}"
CELLS = ["wgo task", "wgo notask", "fineart task", "fineart notask"]


def load(key):
    p = R / f"{key}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rnd(x, nd=1):
    """Round half up on the decimal value as stored (31.85 -> 31.9), not on the binary float."""
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def f1(x):
    return PENDING if x is None else f"{rnd(x)}"


def f2(x):
    return PENDING if x is None else f"{rnd(x, 2)}"


def sign(x):
    v = rnd(x)
    return f"+{v}" if v >= 0 else f"{v}"


def ci(c):
    return f"[{sign(c[0])}, {sign(c[1])}]"


macros = {}


def m(name, value):
    macros[name] = value


# ---------------------------------------------------------------- main table (EgoLabel-Bench, v3)
refs = load("v3_test_refs")
G = refs["groups"]
MAIN = [  # (block title, [(row label, group key, size)])
    ("Teachers (large models that write the training labels)", [
        ("gemini-4-neon, private (hosted API)", "Neon (teacher)", "--"),
        ("Qwen3.6-27B, open weights", "Qwen3.6-27B", "27B")]),
    ("Our 4B students (Qwen3-VL-4B, trained here)", [
        ("Private teacher, not relabeled$^{a}$", "final cleaned", "4B"),
        ("Open teacher, not relabeled$^{c}$", "open direct", "4B"),
        ("Open teacher, relabeled by the student$^{c}$", "open relabel", "4B"),
        ("No teacher (dataset labels)$^{a}$", "final human", "4B")]),
    ("Other small or specialized models, no training by us", [
        ("Qwen3.5-4B", "Qwen3.5-4B", "4B"),
        ("Qwen3-VL-8B", "Qwen3-VL-8B", "8B"),
        ("Qwen3-VL-4B (the student before training)", "Qwen3-VL-4B base", "4B"),
        ("Flora captioner, its own input$^{d}$", "FLORA native", "27B"),
        ("Flora captioner, 5 frames$^{b}$", "FLORA", "27B"),
        ("InternVL3.5-4B", "InternVL3.5-4B", "4B"),
        ("Gemma-4-E4B", "Gemma-4-E4B", "4B")]),
]
FUA = load("followups")
FU0 = FUA["rewrite_student_full"]
G["rewrite"] = [FU0["test"], *FU0["test_cells"]]
FN = load("flora_native_bench")
G["FLORA native"] = [FN["test"], *FN["test_cells"]]
m("ScoreFloraNative", f1(FN["test"]))
m("FloraPickStart", f1(FN["fineart_task_style"]["flora_native"]["pick_start_pct"]))
m("FloraNamesHand", f1(FN["fineart_task_style"]["flora_native"]["names_hand_pct"]))
m("FloraPickOnly", f1(FN["fineart_task_style"]["flora_native"]["pick_only_pct"]))
TS = load("test_sets")
JH = load("judge_human")
H = JH["all"]["sheet_cuong_tran"]
m("HumanN", str(H["n"]))
m("HumanAgree", f1(100 * H["agreement"]))
m("HumanKappa", f2(H["kappa"]))
m("HumanKappaWgo", f2(JH["wgo"]["sheet_cuong_tran"]["kappa"]))
m("HumanKappaFa", f2(JH["fineart100"]["sheet_cuong_tran"]["kappa"]))
m("JudgeOnlyAccepts", str(H["table"]["ref_false_ours_true"]))
H2 = JH["all"]["sheet_the_vi_chau"]
HH = JH["all"]["rater_vs_rater"]
m("HumanAgreeTwo", f1(100 * H2["agreement"]))
m("HumanKappaTwo", f2(H2["kappa"]))
m("RaterAgree", f1(100 * HH["agreement"]))
m("RaterKappa", f2(HH["kappa"]))
m("JudgeOnlyAcceptsTwo", str(H2["table"]["ref_false_ours_true"]))
m("PersonOnlyAcceptsTwo", str(H2["table"]["ref_true_ours_false"]))
m("PersonOnlyAccepts", str(H["table"]["ref_true_ours_false"]))
RC2 = load("relabel_compound")
m("RelChangedReal", f1(RC2["changed_beyond_punctuation_pct"]))
m("RelShortened", "{:,}".format(RC2["teacher_already_placed"]).replace(",", "{,}"))
m("RelAdded", "{:,}".format(RC2["teacher_pick_only"]).replace(",", "{,}"))
JS = load("judge_small")["candidates"]
judge_rows = []
for _k, _label in (("qwen3p5-4b", r"\textbf{Qwen3.5-4B} (chosen)"), ("qwen3-4b-2507", "Qwen3-4B-Instruct-2507"),
                   ("gemma4-e4b", "Gemma 4 E4B")):
    _c = JS[_k]["pooled"]
    judge_rows.append(" & ".join([_label, f1(100 * _c["agreement"]), f2(_c["kappa"]),
                                  f1(100 * _c["false_accept_rate"]), f1(100 * _c["false_reject_rate"])]) + " \\\\")
judge_small_table = "\n".join(judge_rows)
TO = load("task_overlap")
m("TaskInWgo", str(TO["wgo"]["label_inside_task"]))
m("TaskInFa", str(TO["fineart100"]["label_inside_task"]))
for name, ds in [("Wgo", "wgo"), ("Fa", "fineart100")]:
    m("GoldPick" + name, f1(TS[ds]["gold_pick_start_pct"]))
    m("GoldPlace" + name, f1(TS[ds]["gold_place_start_pct"]))
for k, key in [("open direct", "open_direct"), ("open relabel", "open_relabel")]:
    G[k] = [FUA[key]["test"], *FUA[key]["test_cells"]]
MAIN[1][1].insert(0, ("\\textbf{EgoLabel} (private teacher, relabeled)$^{c}$", "rewrite", "4B"))
rows = []
for i, (title, block) in enumerate(MAIN):
    rows.append(("\\midrule\n" if i else "") + f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for label, key, size in block:
        v = G[key]
        rows.append(f"\\quad {label} & {size} & \\textbf{{{f1(v[0])}}} & " + " & ".join(f1(x) for x in v[1:]) + " \\\\")
main_table = "\n".join(rows)

m("ScoreOurs", f1(G["final cleaned"][0]))
m("ScoreTeacher", f1(G["Neon (teacher)"][0]))
m("ScoreBase", f1(G["Qwen3-VL-4B base"][0]))
m("ScoreQwenTwentySeven", f1(G["Qwen3.6-27B"][0]))
m("ScoreHuman", f1(G["final human"][0]))
m("ScoreFloraFive", f1(G["FLORA"][0]))
m("ScoreQwenThreeFiveFour", f1(G["Qwen3.5-4B"][0]))

C = refs["compare"]
NAMES = [("Neon (teacher)", "the private teacher"), ("Qwen3.6-27B", "Qwen3.6-27B (the open teacher)"),
         ("Qwen3.5-4B", "Qwen3.5-4B"),
         ("Qwen3-VL-8B", "Qwen3-VL-8B"), ("Qwen3-VL-4B base", "Qwen3-VL-4B (before training)"), ("FLORA", "FLORA, 5 frames")]
cmp_rows = []
for other, label in NAMES:
    c = C[f"final cleaned vs {other}"]
    cmp_rows.append(f"{label} & {sign(c['diff'])} & {ci(c['ci95'])} & {'yes' if c['clear'] else 'no'} \\\\")
compare_table = "\n".join(cmp_rows)
for name, key in [("DiffBase", "Qwen3-VL-4B base"), ("DiffTeacher", "Neon (teacher)"), ("DiffTwentySeven", "Qwen3.6-27B"),
                  ("DiffOpenStudent", "distill-v2")]:
    m(name, sign(C[f"final cleaned vs {key}"]["diff"]))
    m(name + "CI", ci(C[f"final cleaned vs {key}"]["ci95"]))
m("ScoreOpenStudent", f1(G["distill-v2"][0]))
m("TeacherGain", sign(float(rnd(G["Neon (teacher)"][0])) - float(rnd(G["Qwen3.6-27B"][0]))))

# ---------------------------------------------------------------- ablations (v3 test.json)
T = load("v3_test")
TG, TC = T["groups"], T["compare"]
ABL = [("SFT", "SFT human", "SFT cleaned"),
       ("SFT, trained longer (control)", "control human", "control cleaned"),
       ("SFT + GRPO, no dynamic sampling", "GRPO noDS human", "GRPO noDS cleaned"),
       ("SFT + GRPO, dynamic sampling", "GRPO DS human", "GRPO DS cleaned")]
ablation_table = "\n".join(f"{n} & {f1(TG[h][0])} & {f1(TG[c][0])} \\\\" for n, h, c in ABL)


def macro_cmp(name, key):
    c = TC[key]
    m(name, sign(c["diff"]))
    m(name + "CI", ci(c["ci95"]))


m("ScoreSFTTeacher", f1(TG["SFT cleaned"][0]))  # supervised stage only, teacher captions
m("ScoreSFTMore", f1(TG["control cleaned"][0]))  # supervised training on the GRPO segments, teacher captions
macro_cmp("CleanVsHumanSFT", "SFT cleaned vs SFT human")
macro_cmp("CleanVsHumanGRPO", "GRPO DS cleaned vs GRPO DS human")
macro_cmp("GRPOVsCtlHuman", "GRPO DS human vs control human")
macro_cmp("GRPOVsCtlClean", "GRPO DS cleaned vs control cleaned")
macro_cmp("DSHuman", "GRPO DS human vs GRPO noDS human")
macro_cmp("DSClean", "GRPO DS cleaned vs GRPO noDS cleaned")

S2 = load("v3_s2_best")
m("ValSeedZero", f2(S2["Cds_s0"]["val"][0]))
m("ValSeedOne", f2(S2["Cds_s1"]["val"][0]))

# ---------------------------------------------------------------- student swap, frames, GRPO length
Q = {c["checkpoint"]: c for c in load("v3_student_q35")["checkpoints"]}
m("QThreeFiveVal", f2(Q["grpo-480"]["val"]))
m("QThreeFiveTest", f1(Q["grpo-480"]["test"]))
m("QThreeFiveZS", f1(G["Qwen3.5-4B"][0]))

F = load("v3_frames")["results"]
m("FramesSixteen", f1(F["v3final"]["by_frames"]["16"]["mean"]))  # earlier student, 16 frames at test
# More frames at test time: results/frames_final.json holds the means from the run on the final labeler.
FN = load("frames_final") or {}
FRAME_COUNTS = ("5", "10", "16", "32")
for name, n in [("FramesEgoFive", "5"), ("FramesEgoSixteen", "16"), ("FramesEgoThirtyTwo", "32")]:
    m(name, f1(FN["egolabel"][n]))


def frame_row(name, values):
    return f"{name} & " + " & ".join(values) + " \\\\"


frame_rows = [frame_row(r"\textbf{EgoLabel}", [f1(FN["egolabel"][n]) for n in FRAME_COUNTS])]
frame_rows.append(r"\midrule")
for key, name in [("v3final", "Our student before relabeling"), ("zs", "Qwen3-VL-4B before training")]:
    b = F[key]["by_frames"]
    # 5/10/16 were measured earlier (v3_frames.json); 32 comes from the later run (frames_final.json)
    frame_rows.append(frame_row(name, [f1(b[n]["mean"]) if n in b else f1(FN.get(key, {}).get(n)) for n in FRAME_COUNTS]))
frames_table = "\n".join(frame_rows)

E = load("v3_grpo_ext")["checkpoints"]
grpo_rows = "\n".join(f"{c['step']} & {f2(c['val'])} & {f1(c['test'])} \\\\" for c in E)

# ---------------------------------------------------------------- outside labelers (WGO-Bench, task given)
V2F = load("wgo_v2_vs_flora")
m("WgoOursVTwo", f1(100 * V2F["acc_a"]["subset_avg"]))
m("WgoFloraNative", f1(100 * load("wgo_flora_native")["subset_avg"]))
m("WgoLerobot", f1(100 * load("wgo_lerobot")["subset_avg"]))
m("WgoQwenTwentySeven", f1(G["Qwen3.6-27B"][1]))
m("WgoFloraFive", f1(G["FLORA"][1]))
m("WgoOursVsFlora", sign(100 * V2F["diff_subset_avg"]))
m("WgoOursVsFloraCI", ci([100 * x for x in V2F["bootstrap"]["subset_avg"]["ci95"]]))

# ---------------------------------------------------------------- judge, speed, downstream
J = load("judge_agreement")
m("JudgeN", str(J["n"]))
m("JudgeAgree", f1(100 * J["agreement"]))
m("JudgeKappa", f2(J["kappa"]))

SQ = load("speed_q35")
# The final adapter's speed, from the log of the frame run: 743 WGO-Bench segments, task given, 5 frames. The cell
# starts when the check before it ends and includes reading the videos and extracting the frames.
_log = (HERE / "raw" / "frames" / "run.txt").read_text(encoding="utf-8")


def _at(marker):
    line = next(x for x in _log.splitlines() if marker in x)
    return datetime.datetime.strptime(line.split("|")[1], "%Y-%m-%d %H:%M:%S")


_secs = (_at("|label egolabel f5 wgo task:") - _at("|smoke 32 frames")).total_seconds()
SO = {"segments": 743, "seconds": _secs, "segments_per_s": 743 / _secs}
m("SpeedOurs", f2(SO["segments_per_s"]))
m("SpeedQThreeFive", f2(SQ["segments_per_s"]))
m("SpeedSegments", str(SO["segments"]))

m("LiberoGoalOrig", f1(load("libero_orig_goal")["success_rate"]))
m("LiberoParaOrig", f1(load("libero_orig_para")["success_rate"]))
for name, key in [("LiberoGoalOurs", "libero_ours_goal"), ("LiberoParaOurs", "libero_ours_para")]:
    d = load(key)
    m(name, f1(d["success_rate"]) if d else PENDING)

RC = load("rc_label_check")
m("RcDemos", str(RC["demonstrations"]))
m("RcSegments", str(RC["models"]["ours"]["segments"]))
m("RcBar", "{:.0f}".format(RC["bar_percent"]))
for name, key in [("RcOurs", "ours"), ("RcQwen", "qwen36"), ("RcBase", "base")]:
    m(name, f1(RC["models"][key]["percent"]))
RP = load("rc_policy")  # subtask success of the two policies
m("RcDataSub", f1(RP["dataset"]["subtask"]))
m("RcOursSub", f1(RP["ours"]["subtask"]))
m("RcDataSteps", "{}/{}".format(*RP["dataset"]["subtasks"]))
m("RcOursSteps", "{}/{}".format(*RP["ours"]["subtasks"]))
DF = RP["difference"]
RB = load("rc_benchmark_paper")
CL = load("rc_clean")
m("RcInTask", str(CL["step_sentence_inside_task"]))
m("RcSameAsData", str(CL["labeler_equals_dataset"]))
m("RcTagged", str(CL["dataset_sentences_with_region_tag"]))
m("RcPolicyOurs", "{:,}".format(CL["policy_sentence_equals_labeler"]).replace(",", "{,}"))
for name, key in [("Rc", "robocerebra"), ("Train", "train"), ("Wgo", "wgo"), ("Fa", "fineart")]:
    for suffix, q in [("Lo", "p10"), ("Med", "median"), ("Hi", "p90")]:
        m(name + "Sec" + suffix, f1(CL["seconds"][key][q]))
RC_COLS = ["avg", "Random_Disturbance", "Observation_Mismatching", "Memory_Exploration", "Memory_Execution", "Mix", "Ideal"]


def rc_cells(values, fmt=f1):
    return " & ".join(fmt(values[c]) for c in RC_COLS)


def two(x):  # quoted numbers keep the two decimals of their source
    return "{:.2f}".format(x)


def rc_ours(arm):
    v = {"avg": RP[arm]["avg"], "Ideal": RP[arm]["subtask"]}
    v.update({k: t["subtask"] for k, t in RP[arm]["by_type"].items()})
    return rc_cells(v)


m("RcRowLibero", rc_cells(RB["rows"]["libero"], two))
m("RcRowTuned", rc_cells(RB["rows"]["tuned"], two))
m("RcRowPlanner", rc_cells(RB["rows"]["planner"], two))
m("RcRowHier", rc_cells(RB["rows"]["hier"], two))
m("RcRowGT", rc_cells(RB["rows"]["gtplan"], two))
m("RcRowData", rc_ours("dataset"))
m("RcRowOurs", rc_ours("ours"))
m("RcDataAvg", f1(RP["dataset"]["avg"]))
m("RcOursAvg", f1(RP["ours"]["avg"]))
m("RcAvgLoss", "{:.0f}".format(100 * (1 - RP["ours"]["avg"] / RP["dataset"]["avg"])))
m("RcTheirGT", two(RB["rows"]["gtplan"]["avg"]))
T, O = RB["their_training"], RB["our_training"]
m("RcSampleRatio", "{:.0f}".format(T["steps"] * T["batch"] / (O["steps"] * O["batch"])))
for name, arm in [("RcDataAll", "dataset"), ("RcOursAll", "ours")]:
    m(name, f1(RP[arm]["all_types"]["subtask"]))
m("RcDiff", f1(DF["subtask"]))
m("RcDiffCI", "[{}, {}]".format(f1(DF["ci95"][0]), f1(DF["ci95"][1])))
m("RcWorse", str(DF["cases_dataset_better"]))
m("RcBetter", str(DF["cases_ours_better"]))
m("RcCases", str(DF["cases"]))

# ---------------------------------------------------------------- cost
TCst, TH = load("teacher_cost"), load("train_hours")
usd_k = TCst["benchmark_usd_per_1000"]
m("CostTeacherPerK", f2(usd_k))
m("BenchLabels", "{:,}".format(TCst["benchmark_labels"]).replace(",", "{,}"))
m("TestSegments", "{:,}".format(TCst["benchmark_labels"] // 2).replace(",", "{,}"))  # each tested with and without the task
m("BenchUSD", f2(TCst["benchmark_usd"]))
m("TrainLabels", "{:,}".format(TCst["training_labels"]).replace(",", "{,}"))
m("TrainUSD", "{:,.0f}".format(TCst["training_usd"]).replace(",", "{,}"))
m("BreakEven", "{:,}".format(int(round(TCst["training_usd"] / usd_k * 1000, -3))).replace(",", "{,}"))
m("TrainGPUHours", f1(TH["total_gpu_hours"]))
sec_k, sec_kq = 1000 / SO["segments_per_s"], 1000 / SQ["segments_per_s"]
m("SecPerK", str(rnd(sec_k, 0)))
m("CostPerKPerDollar", str(rnd(sec_k / 3600, 3)))  # USD per 1,000 labels for each USD of GPU-hour price
price = load("gpu_price")["usd_per_gpu_hour"]
m("GpuPrice", f2(price))
m("CostPerKOurs", str(rnd(sec_k / 3600 * price, 3)))
m("CostPerKQ", str(rnd(sec_kq / 3600 * price, 3)))
m("MinPerKOurs", f1(sec_k / 60))  # minutes to label 1,000 segments at the measured speed
m("MinPerKQ", f1(sec_kq / 60))
m("CostPerKPerDollarQ", str(rnd(sec_kq / 3600, 3)))
m("HoursPerMOurs", str(round(sec_k * 1000 / 3600)))  # hours to label a million segments
m("TeacherUSDPerM", f"{round(usd_k * 1000, -2):,.0f}".replace(",", "{,}"))

PRICES = (0.25, 4.0)  # USD per GPU-hour drawn in the figure; no rental price is assumed beyond this range


def bar(sec, score, style):
    lo, hi = (sec / 3600 * p for p in PRICES)
    return f"\\addplot[{style}] coordinates {{({lo:.5f},{rnd(score)}) ({hi:.5f},{rnd(score)})}};"


figure = "\n".join([
    bar(sec_k, G["rewrite"][0], "ourbar"), bar(sec_kq, G["Qwen3.5-4B"][0], "otherbar"),
    f"\\addplot[teacherpt] coordinates {{({usd_k},{rnd(G['Neon (teacher)'][0])})}};",
    f"\\node[font=\\scriptsize,anchor=south] at (axis cs:0.04,{rnd(G['rewrite'][0])}) "
    f"{{EgoLabel (4B): {rnd(G['rewrite'][0])}}};",
    f"\\node[font=\\scriptsize,anchor=north] at (axis cs:0.04,{rnd(G['Qwen3.5-4B'][0])}) "
    f"{{Qwen3.5-4B, untrained: {rnd(G['Qwen3.5-4B'][0])}}};",
    f"\\node[font=\\scriptsize,anchor=east] at (axis cs:20,{rnd(G['Neon (teacher)'][0])}) "
    f"{{private teacher: {rnd(G['Neon (teacher)'][0])}, \\${rnd(usd_k, 2)}}};",
])

# ---------------------------------------------------------------- open-teacher experiment on its own test (WGO, task given)
for name, key in [("VTwoZS", "v2_zs"), ("VTwoHuman", "v2_human24k"), ("VTwoClean", "v2_clean24k"),
                  ("VTwoGRPO", "v2_grpo_ds"), ("VTwoGRPONoDS", "v2_grpo_nods")]:
    m(name, f1(100 * load(key)["subset_avg"]))

# ---------------------------------------------------------------- follow-up tests, reward judge, segmentation
FU = load("followups")
for name, key in [("SizeEight", "size_8b"), ("SizeTwo", "size_2b"), ("RewCtl", "rewrite_control"),
                  ("RewStu", "rewrite_student"), ("RewFull", "rewrite_student_full")]:
    m(name + "Val", f2(FU[key]["val"]))
    m(name + "Test", f1(FU[key]["test"]))
RJ = load("reward_judge")
m("RJAgree", f1(100 * RJ["agreement"]))
m("RJKappa", f2(RJ["kappa"]))
m("RJFalseAccept", f1(100 * RJ["false_accept"]))
for name, key in [("SegFlora", "seg_flora"), ("SegQwen", "seg_qwen38")]:
    m(name, f2(load(key)["micro"]["f1"]))
m("WgoOursPrivate", f1(G["final cleaned"][1]))
m("RewFullVsBase", sign(float(rnd(FU["rewrite_student_full"]["test"])) - float(rnd(G["final cleaned"][0]))))

# ---------------------------------------------------------------- student rewrites the teacher labels
FP = load("followups_paired")
for name, key in [("RewVsMain", "rewrite_full vs main"), ("RewVsQwen", "rewrite_full vs qwen36"),
                  ("RewVsTeacher", "rewrite_full vs teacher"), ("RewSmall", "rewrite_small vs control_small")]:
    m(name, sign(FP["compare"][key]["diff"]))
    m(name + "CI", ci(FP["compare"][key]["ci95"]))
cells_main = G["final cleaned"][1:]
for name, i in [("WgoT", 0), ("WgoN", 1), ("FaT", 2), ("FaN", 3)]:
    m("RewCell" + name, f1(FU0["test_cells"][i]))
    m("MainCell" + name, f1(cells_main[i]))
m("PickOnlyMain", f1(FP["pick_only"]["v3-s2-Cds-s0"]))
m("PickOnlyRew", f1(FP["pick_only"]["rewrite_full"]))
m("RewDiffer", f1(FP["rewrite_labels"]["differ_pct"]))
m("RewSegments", "{:,}".format(FP["rewrite_labels"]["segments"]).replace(",", "{,}"))

# ---------------------------------------------------------------- example segments (figure 2)
def esc(t):
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        t = t.replace(a, b)
    return t


EX = json.loads((HERE / "figures" / "examples.json").read_text(encoding="utf-8"))["examples"]
with gzip.open(HERE / "raw" / "v4" / "test" / "bfull" / "fineart100-task" / "preds.jsonl.gz", "rt", encoding="utf-8") as f:
    restated = {j["segment_id"]: j["label"] for j in map(json.loads, f)}
blocks, full = [], []
for i, e in enumerate(EX, 1):
    frames = "\\hfill".join(f"\\includegraphics[width=0.196\\linewidth]{{figures/ex{i}_{k}.jpg}}" for k in range(1, 6))
    ours = restated[e["segment_id"]]
    blocks.append(f"\\noindent\\colorbox{{black!8}}{{\\parbox{{\\dimexpr\\linewidth-2\\fboxsep}}{{\\textbf{{Task:}} {esc(e['task'])}}}}}\\par\\nointerlineskip\\vspace{{2pt}}\n"
                  f"\\noindent {frames}\\par\\vspace{{2pt}}\n"
                  "\\begin{tabularx}{\\linewidth}{@{\\hspace{3pt}}p{27mm}X@{}}\n"
                  f"Human & {esc(e['gold'])}\\\\\n"
                  f"\\textcolor{{black!55}}{{4B before training}} & \\textcolor{{black!55}}{{{esc(e['labels']['base'])}}}\\\\\n"
                  f"\\textcolor{{black!55}}{{Qwen3.6-27B}} & \\textcolor{{black!55}}{{{esc(e['labels']['qwen36_27b'])}}}\\\\\n"
                  f"\\rowcolor{{blue!10}}\\textbf{{EgoLabel}} & \\textbf{{{esc(ours)}}}\\\\\n"
                  "\\end{tabularx}\\par")
    lines = [("Human label", e["gold"]), ("4B before training", e["labels"]["base"]),
             ("Qwen3.6-27B", e["labels"]["qwen36_27b"]), ("EgoLabel", ours)]
    full.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{Task: {esc(e['task'])}}}}}\\\\\n" +
                "".join(f"\\quad {n} & {esc(t)}\\\\\n" for n, t in lines))
examples = "\\vspace{5pt}\n".join(blocks)
examples_full = "\\midrule\n".join(full)

for name, src in [("GapTeacher", "DiffTeacher"), ("RewGapTeacher", "RewVsTeacher"), ("TeacherGainAbs", "TeacherGain"),
                  ("OpenGapAbs", "DiffOpenStudent")]:
    m(name, macros[src].lstrip("+-"))  # unsigned, for running text

for name, key in [("EtoEGiven", "e2e_given"), ("EtoENone", "e2e_none")]:
    m(name, f2(load(key)["micro"]["e2e_f1"]))
m("EtoELabelAcc", f1(100 * load("e2e_given")["micro"]["label_acc_on_matches"]))
for name, sub in [("SegHomer", "homer"), ("SegGalaxea", "galaxea")]:
    m(name, f2(load("e2e_given")["per_subset"][sub]["f1"]))

RA = load("relabel_analysis")
m("RelSegments", "{:,}".format(RA["training"]["segments"]).replace(",", "{,}"))
m("RelChanged", f1(RA["training"]["changed_pct"]))
m("RelPickToPlace", "{:,}".format(RA["training"]["pick_to_place"]).replace(",", "{,}"))
m("RelPlaceToPick", str(RA["training"]["place_to_pick"]))
m("FaGoldPick", "1{,}396")
dur_rows = []
for name, key in [("Teacher labels (main, seed 0)", "teacher_labels"), ("Relabeled by the student", "relabeled")]:
    b = RA["fineart_task"][key]["accuracy_by_duration"]
    dur_rows.append(name + " & " + " & ".join(f1(b[k]["acc"]) for k in ("<5 s", "5-10 s", "10-20 s", ">=20 s")) + " \\\\")
n_rows = " & ".join(f"n={RA['fineart_task']['relabeled']['accuracy_by_duration'][k]['n']}" for k in ("<5 s", "5-10 s", "10-20 s", ">=20 s"))
dur_rows.append("\\textit{segments} & " + n_rows + " \\\\")
relabel_duration = "\n".join(dur_rows)
SZ = load("v3_test")["checkpoints"]["v3-s2-Cds-s0"]
def _verdicts(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return {r["id"]: bool(r["match"]) for r in map(json.loads, f) }
for _st, _name in (("wgo", "Wgo"), ("fineart100", "Fa")):
    _old = _verdicts(HERE / "raw" / "v3" / "test" / "main_s0" / (_st + "-task") / "judged.jsonl.gz")
    _new = _verdicts(HERE / "raw" / "v4" / "test" / "bfull" / (_st + "-task") / "judged.jsonl.gz")
    assert _old.keys() == _new.keys()
    m("RelFixed" + _name, str(sum(_new[k] and not _old[k] for k in _old)))
    m("RelBroke" + _name, str(sum(_old[k] and not _new[k] for k in _old)))

def _shape(path):
    """Mean words and share of 'pick up ... and place ...' captions on FineART-100, task given."""
    import re
    with gzip.open(HERE / "raw" / path / "fineart100-task" / "judged.jsonl.gz", "rt", encoding="utf-8") as f:
        pr = [json.loads(line)["pred_label"] for line in f]
    pick = re.compile(r"^\s*(pick|grasp|grab|lift|take)\b", re.I)
    place = re.compile(r"\b(place|put|set|insert|move|transfer|position|arrange|stack|align|hang|drop)\b", re.I)
    both = sum(bool(pick.match(x)) and bool(place.search(x)) for x in pr)
    return f1(sum(len(x.split()) for x in pr) / len(pr)), f1(100 * both / len(pr))
for _name, _path in (("Old", "v3/test/main_s0"), ("New", "v4/test/bfull"), ("RewRew", "v4/test/rwreward"),
                     ("OpenOld", "v4/test/odirect"), ("OpenNew", "v4/test/orelabel")):
    _w, _b = _shape(_path)
    m("Words" + _name, _w)
    m("Both" + _name, _b)
m("MainScoreSeedZero", f1(SZ[0]))
for name, i in [("WgoT", 1), ("WgoN", 2), ("FaT", 3), ("FaN", 4)]:
    m("MainSZCell" + name, f1(SZ[i]))
m("RewVsMainSZ", sign(FP["compare"]["rewrite_full vs main_seed0"]["diff"]))
m("RewVsMainSZCI", ci(FP["compare"]["rewrite_full vs main_seed0"]["ci95"]))

# ---------------------------------------------------------------- 2x2: teacher x (labels as given / relabeled by the student)
SEED0 = [SZ[0], *SZ[1:5]]  # private teacher, labels as given, seed 0 (the run the others are paired with)
TWO = [("Private (gemini-4-neon)", G["Neon (teacher)"][0], SEED0[0], FU0["test"], "rewrite_full vs main_seed0"),
       ("Open (Qwen3.6-27B)", G["Qwen3.6-27B"][0], FUA["open_direct"]["test"], FUA["open_relabel"]["test"],
        "open_relabel vs open_direct")]
two_rows = []
for name, t, d, r, key in TWO:
    c = FP["compare"][key]
    two_rows.append(f"{name} & {f1(t)} & {f1(d)} & \\textbf{{{f1(r)}}} & {sign(c['diff'])} {ci(c['ci95'])} \\\\")
cd, cr = FP["compare"]["open_direct vs main_seed0"], FP["compare"]["rewrite_full vs open_relabel"]
two_rows.append("\\midrule\n\\textit{Private minus open} & "
                f"{sign(float(rnd(G['Neon (teacher)'][0])) - float(rnd(G['Qwen3.6-27B'][0])))} & "
                f"{sign(-cd['diff'])} {ci([-cd['ci95'][1], -cd['ci95'][0]])} & {sign(cr['diff'])} {ci(cr['ci95'])} & \\\\")
twobytwo = "\n".join(two_rows)

for name, key in [("OpenDirect", "open_direct"), ("OpenRel", "open_relabel"), ("RelReward", "relabel_reward"),
                  ("SizeTwentySeven", "student_27b")]:
    m(name + "Val", f2(FUA[key]["val"]))
    m(name + "Test", f1(FUA[key]["test"]))
for name, key in [("OpenRelVsDirect", "open_relabel vs open_direct"), ("OpenDirectVsMain", "open_direct vs main_seed0"),
                  ("RewVsOpenRel", "rewrite_full vs open_relabel"), ("OpenDirectVsQwen", "open_direct vs qwen36"),
                  ("OpenRelVsQwen", "open_relabel vs qwen36"), ("RelRewardVsRew", "relabel_reward vs rewrite_full"),
                  ("TwentySevenVsMain", "size_27b vs main_seed0"), ("TwentySevenVsQwen", "size_27b vs qwen36")]:
    m(name, sign(FP["compare"][key]["diff"]))
    m(name + "CI", ci(FP["compare"][key]["ci95"]))
m("NeonDirectVsOpenDirect", sign(-cd["diff"]))
m("NeonDirectVsOpenDirectCI", ci([-cd["ci95"][1], -cd["ci95"][0]]))
for name, key in [("OpenRelCell", "open_relabel"), ("OpenDirCell", "open_direct"), ("RelRewardCell", "relabel_reward")]:
    for c, i in [("WgoT", 0), ("WgoN", 1), ("FaT", 2), ("FaN", 3)]:
        m(name + c, f1(FUA[key]["test_cells"][i]))
for name, key in [("RelOpen", "rewrite_labels_open"), ("RelPool", "rewrite_labels_grpo_pool")]:
    d = FP[key]
    m(name + "Segments", "{:,}".format(d["segments"]).replace(",", "{,}"))
    m(name + "Kept", f1(d["kept_pct"]))
    m(name + "Changed", f1(d["differ_pct"]))
    m(name + "PickBefore", f1(d["pick_starts"][0]))
    m(name + "PickAfter", f1(d["pick_starts"][1]))
import re as _re
_m = _re.search(r"teacher ([\d.]+)% -> new ([\d.]+)%", (HERE / "raw" / "v4" / "rewrite_full.log").read_text(encoding="utf-8"))
m("RelFullPickBefore", f1(float(_m.group(1))))
m("RelFullPickAfter", f1(float(_m.group(2))))
for name, src in [("RelRewardGapAbs", "RelRewardVsRew"), ("TwentySevenGapAbs", "TwentySevenVsMain"),
                  ("NeonDirectGapAbs", "NeonDirectVsOpenDirect")]:
    m(name, macros[src].lstrip("+-"))

# ---------------------------------------------------------------- write
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "tables" / "judge_small.tex").write_text(judge_small_table + "\n", encoding="utf-8")
TV = load("teacher_val")
TVR = TV["runs"]
for _n, _k in (("Neon", "neon_medium"), ("Astra", "astra_high"), ("QwenBest", "qwen38"), ("QwenOpen", "qwen36")):
    m(f"Tv{_n}", f1(100 * TVR[_k]["score"]))
m("TvNeonCost", f2(TVR["neon_medium"]["cost_usd"]))
m("TvAstraCost", f2(TVR["astra_high"]["cost_usd"]))
_D = TV["astra_high_minus_neon_medium"]
m("TvGap", f1(-100 * _D["diff"]))
m("TvGapCI", ci([-100 * _D["ci95"][1], -100 * _D["ci95"][0]]))
_tv_rows = []
for _k, _label in (("neon_medium", r"\textbf{gemini-4-neon, medium effort} (used)"), ("neon_high", "gemini-4-neon, high"),
                   ("astra_high", "GPT-6.2 Astra, high"), ("astra_xhigh", "GPT-6.2 Astra, xhigh"),
                   ("astra_medium", "GPT-6.2 Astra, medium"), ("flash38", "Gemini 3.8 Flash, medium"),
                   ("qwen38", "Qwen3.8-27B, open, reasoning on"), ("qwen36", "Qwen3.6-27B, our open teacher")):
    _v = TVR[_k]
    _cost = "--" if _v["cost_usd"] is None else f2(_v["cost_usd"])
    _tv_rows.append(" & ".join([_label, f1(100 * _v["score"])] + [f1(100 * _v["subsets"][_x]) for _x in ("hdepic", "robointer", "galaxea")] + [_cost]) + r" \\")
(HERE / "tables" / "teacher_val.tex").write_text("\n".join(["% Written by make_numbers.py. Do not edit by hand.", r"\begin{tabular}{lccccc}", r"\toprule",
    r"Model & Score & HD-EPIC & RoboInter & Galaxea & Cost \\", r"\midrule", *_tv_rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

lines = ["% Written by make_numbers.py from results/*.json. Do not edit by hand.",
         r"\providecommand{\pending}{\textcolor{red}{[pending]}}"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
tab = HERE / "tables"
tab.mkdir(exist_ok=True)
for name, body in [("main", main_table), ("compare", compare_table), ("ablation", ablation_table),
                   ("frames", frames_table), ("grpo_length", grpo_rows), ("cost_quality", figure), ("examples", examples), ("examples_full", examples_full), ("relabel_duration", relabel_duration),
                   ("twobytwo", twobytwo)]:
    (tab / f"{name}.tex").write_text("% Written by make_numbers.py. Do not edit by hand.\n" + body + "\n", encoding="utf-8")
print(f"NUMBERS|{len(macros)} macros, {sum(v == PENDING for v in macros.values())} pending")
