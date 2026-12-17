"""Draw the report figures from distill/results/ into distill/results/figures/.

    python distill/analysis/make_figures.py

Needs matplotlib. Every number comes from the committed score and prediction files.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "figures"

# Colors: one per model, the same in every figure.
CLEANED = "#257de0"   # blue
HUMAN = "#f47230"     # orange
ZERO_SHOT = "#9c9c9c"  # gray
GRPO = "#00b894"      # aqua
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def score(folder, name):
    """Average over subsets, its 95% interval, and the per-subset accuracies (all in %)."""
    s = json.loads((RESULTS / folder / f"score_{name}.json").read_text(encoding="utf-8"))
    lo, hi = s["subset_avg_ci95"]
    per = {k: 100 * v["acc"] for k, v in s["per_subset"].items()}
    return 100 * s["subset_avg"], 100 * lo, 100 * hi, per


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def curve(ax, xs, folder, arm, color, marker, label, shift, label_dy):
    """One arm's line with 95% interval bars and a label at its right end.
    `shift` moves the points sideways so the two arms' bars do not overlap; `label_dy` moves the label up or down."""
    ys, los, his = [], [], []
    for n in xs:
        y, lo, hi, _ = score(folder, f"{arm}_s0_{n}")
        ys.append(y)
        los.append(y - lo)
        his.append(hi - y)
    pos = [i + shift for i in range(len(xs))]
    ax.errorbar(pos, ys, yerr=[los, his], color=color, marker=marker, markersize=7, linewidth=2,
                elinewidth=1, capsize=3, markeredgecolor="white", markeredgewidth=1.5, label=label)
    if label_dy is not None:
        ax.annotate(label, (pos[-1], ys[-1]), xytext=(10, label_dy), textcoords="offset points",
                    va="center", color=TEXT, fontsize=10)


def reference_line(ax, y, label):
    """A dashed horizontal line with its name just below it, at the left edge."""
    ax.axhline(y, color=ZERO_SHOT, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(label, (0.01, y), xycoords=("axes fraction", "data"), xytext=(0, -12),
                textcoords="offset points", color=MUTED, fontsize=9)


def fig_validation_vs_wgo():
    """Left: validation (original labels as reference). Right: WGO-Bench. Same y scale."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True,
                                      gridspec_kw={"width_ratios": [7, 3]})
    val_x = [1000, 2000, 4000, 8000, 12000, 16000, 24000]
    wgo_x = [12000, 16000, 24000]
    for ax, folder, xs in ((left, "val", val_x), (right, "wgo", wgo_x)):
        style(ax)
        curve(ax, xs, folder, "human", HUMAN, "s", "SFT, human labels", -0.08, None)
        curve(ax, xs, folder, "cleaned", CLEANED, "o", "SFT, cleaned labels", 0.08, None)
        ax.axhline(score(folder, "base")[0], color=ZERO_SHOT, linewidth=1.3, linestyle=(0, (4, 3)),
                   label="zero-shot 4B (no training)")
        ax.set_xticks(range(len(xs)), [f"{n // 1000}k" for n in xs])
        ax.set_xlim(-0.4, len(xs) - 0.6)
        ax.set_xlabel("training segments", color=MUTED)
    right.axhline(48.7, color=TEACHER, linewidth=1.3, linestyle=(0, (1, 2)), label="teacher 27B, zero-shot")
    named = dict(zip(*left.get_legend_handles_labels()[::-1]))
    named.update(zip(*right.get_legend_handles_labels()[::-1]))
    fig.legend(handles=list(named.values()), labels=list(named), loc="upper center", bbox_to_anchor=(0.5, 0.06), ncols=4, frameon=False,
               fontsize=9.5, labelcolor=TEXT)
    left.set_ylabel("accuracy, average over sources (%)", color=MUTED)
    left.set_title("Validation: judged against each source's own labels", loc="left", color=TEXT, fontsize=11)
    right.set_title("WGO-Bench (test)", loc="left", color=TEXT, fontsize=11)
    left.set_ylim(25, 56)
    fig.text(0.01, -0.06, "Bars: 95% bootstrap intervals over episodes. One seed per arm.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "validation_vs_wgo.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_wgo_subsets():
    """WGO-Bench accuracy per subset for the final models (24k) and zero-shot."""
    subsets = ["homer", "robointer_droid", "galaxea"]
    names = {"homer": "homer\n(egocentric, 470)", "robointer_droid": "robointer_droid\n(single arm, 150)",
             "galaxea": "galaxea\n(bimanual, 123)"}
    models = [("base", "zero-shot", ZERO_SHOT), ("human_s0_24000", "human 24k", HUMAN),
              ("cleaned_s0_24000", "cleaned 24k", CLEANED)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    width = 0.26
    for i, (name, label, color) in enumerate(models):
        per = score("wgo", name)[3]
        xs = [j + (i - 1) * (width + 0.02) for j in range(len(subsets))]
        ys = [per[s] for s in subsets]
        ax.bar(xs, ys, width=width, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 3), textcoords="offset points",
                        ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(subsets)), [names[s] for s in subsets])
    ax.set_ylabel("accuracy (%)", color=MUTED)
    ax.set_ylim(0, 62)
    ax.legend(frameon=False, loc="upper left", ncols=3, labelcolor=TEXT)
    ax.set_title("WGO-Bench by subset, SFT models after 24k segments", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "wgo_by_subset.png", dpi=160)
    plt.close(fig)


def label_stats(path, key):
    """Per WGO-Bench subset: mean words per label, and % of labels that name a hand."""
    by = {"homer": [], "robointer_droid": [], "galaxea": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        seg = row.get("segment_id") or row["id"]
        subset = next(k for k in by if seg.startswith(k.split("_")[0]))
        by[subset].append((row.get(key) or "").lower())
    words = {k: sum(len(t.split()) for t in v) / len(v) for k, v in by.items()}
    hand = {k: 100 * sum(bool(re.search(r"\bhands?\b", t)) for t in v) / len(v) for k, v in by.items()}
    return words, hand


def fig_label_form():
    """Left: words per label. Right: % of labels that name a hand. WGO-Bench, per subset."""
    subsets = ["homer", "robointer_droid", "galaxea"]
    wgo = RESULTS / "wgo"
    rows = [("WGO-Bench gold", label_stats(wgo / "judged_base.jsonl", "gold_label"), TEXT, "|"),
            ("zero-shot", label_stats(wgo / "preds_base.jsonl", "label"), ZERO_SHOT, "D"),
            ("human 24k", label_stats(wgo / "preds_human_s0_24000.jsonl", "label"), HUMAN, "s"),
            ("cleaned 24k", label_stats(wgo / "preds_cleaned_s0_24000.jsonl", "label"), CLEANED, "o")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, which, title, xlim in ((left, 0, "Words per label (mean)", (4, 14)),
                                   (right, 1, "Labels that name a hand (%)", (-5, 100))):
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        for i, (name, stats, color, marker) in enumerate(rows):
            ys = [j + (i - 1.5) * 0.17 for j in range(len(subsets))]
            size = 160 if marker == "|" else 60
            ax.scatter([stats[which][s] for s in subsets], ys, color=color, marker=marker, s=size,
                       label=name, linewidths=2 if marker == "|" else 1.5,
                       edgecolors=None if marker == "|" else "white", zorder=3)
        ax.set_xlim(*xlim)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    left.set_yticks(range(len(subsets)), subsets)
    left.invert_yaxis()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False, fontsize=9.5,
               labelcolor=TEXT)
    fig.savefig(OUT / "label_form.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


LIGHT = "#d9d9d9"
NO_DS = "#8a63d2"     # purple: GRPO without dynamic sampling
TEACHER = "#4d4d4d"   # dark gray
RUNS = (("cleaned12k_s0", "GRPO without DS", NO_DS), ("cleaned12k_ds_s0", "GRPO with DS (selected)", GRPO))


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mean_last(values, n=20):
    """Mean of the last n values at every position (a smoothed curve)."""
    return [sum(values[max(0, i - n + 1): i + 1]) / len(values[max(0, i - n + 1): i + 1]) for i in range(len(values))]


def fig_final_results():
    """WGO-Bench, all main models: subset average (main metric) and pooled accuracy, with 95% intervals."""
    g = RESULTS / "grpo" / "wgo"
    models = [("zero-shot (no training)", RESULTS / "wgo", "base", ZERO_SHOT),
              ("SFT, human labels, 24k", RESULTS / "wgo", "human_s0_24000", HUMAN),
              ("SFT, cleaned labels, 12k", RESULTS / "wgo", "cleaned_s0_12000", CLEANED),
              ("SFT, cleaned labels, 24k", RESULTS / "wgo", "cleaned_s0_24000", CLEANED),
              ("cleaned 12k + GRPO without DS", g, "grpo_cleaned12k_s0_240", NO_DS),
              ("cleaned 12k + GRPO with DS (selected)", g, "grpo_cleaned12k_ds_s0_240", GRPO)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, key, title in ((axes[0], "subset_avg", "Average over the 3 subsets (main metric)"),
                           (axes[1], "pooled", "Pooled over all 743 segments")):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for i, (label, d, m, color) in enumerate(models):
            s = json.loads((d / f"score_{m}.json").read_text(encoding="utf-8"))
            y, (lo, hi) = 100 * s[key], s[f"{key}_ci95"]
            ax.barh(i, y, color=color, height=0.62)
            ax.errorbar(y, i, xerr=[[y - 100 * lo], [100 * hi - y]], color=TEXT, elinewidth=1, capsize=3)
            ax.annotate(f"{y:.1f}", (0, i), xytext=(6, 0), textcoords="offset points", va="center",
                        color="white", fontsize=9.5, fontweight="bold")
        teacher = 48.7 if key == "subset_avg" else 48.0
        ax.axvline(teacher, color=TEACHER, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate(f"teacher (27B), zero-shot: {teacher}", (teacher, -0.55), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="bottom", color=TEACHER, fontsize=9)
        ax.set_xlim(0, 66)
        ax.set_ylim(len(models) - 0.5, -1.0)
        ax.set_xlabel("accuracy (%)", color=MUTED)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    axes[0].set_yticks(range(len(models)), [m[0] for m in models])
    fig.text(0.01, 0.01, "WGO-Bench, Qwen3-VL-4B + LoRA. Black bars: 95% bootstrap intervals over episodes. One seed.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "final_results.png", dpi=160)
    plt.close(fig)


def fig_grpo_training():
    """Left: training reward of both runs. Right: segments per step that the update actually learns from."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9))
    style(left)
    style(right)
    for run, label, color in RUNS:
        d = RESULTS / "grpo" / "train" / run
        log = rows(d / "train_log.jsonl")
        steps = [r["step"] for r in log]
        left.plot(steps, mean_last([r["reward"] for r in log]), color=color, linewidth=2, label=label)
        seg = rows(d / "segment_rewards.jsonl")
        used = [sum(len(set(s["rewards"])) > 1 for s in seg if s["step"] == st) for st in steps]
        tried = [sum(s["step"] == st for s in seg) for st in steps]
        right.plot(steps, mean_last(used), color=color, linewidth=2)
        if run.endswith("ds_s0"):
            right.plot(steps, mean_last(tried), color=color, linewidth=1.5, linestyle=(0, (4, 3)))
    left.set_ylim(0.4, 0.8)
    left.set_xlim(0, 245)
    left.set_xlabel("GRPO step", color=MUTED)
    left.set_title("Training reward (mean of the last 20 steps)", loc="left", color=TEXT, fontsize=11)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.07), ncols=2,
               frameon=False, fontsize=10, labelcolor=TEXT)
    right.set_ylim(0, 10.5)
    right.set_xlim(0, 245)
    right.set_xlabel("GRPO step", color=MUTED)
    right.set_title("Segments per step (mean of the last 20 steps)", loc="left", color=TEXT, fontsize=11)
    from matplotlib.lines import Line2D
    right.legend(handles=[Line2D([], [], color=MUTED, linewidth=2, label="used (8 rewards not all the same)"),
                          Line2D([], [], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), label="tried (DS only)")],
                 frameon=False, loc="lower right", bbox_to_anchor=(1, 0.42), fontsize=9, labelcolor=TEXT)
    fig.text(0.01, -0.03, "A segment is used only if its 8 labels do not all get the same reward. "
             "With DS, each step keeps trying segments until it has 4 such segments (at most 12 tries).",
             color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "grpo_training.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_grpo_validation():
    """Validation by GRPO step for both runs: average (original and cleaned references), then each source."""
    g = RESULTS / "grpo"
    steps = [0, 80, 160, 240]

    def score_at(folder, run, step):
        if step == 0:
            d = RESULTS / "val" if folder == "val" else g / "val_cleaned"
            return json.loads((d / "score_cleaned_s0_12000.json").read_text(encoding="utf-8"))
        return json.loads((g / folder / f"score_grpo_{run}_{step}.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(12, 7.6))
    grid = fig.add_gridspec(2, 6, hspace=0.5, wspace=0.9)
    panels = [(fig.add_subplot(grid[0, 0:3]), "val", None, "Average, original labels as reference (used to choose)"),
              (fig.add_subplot(grid[0, 3:6]), "val_cleaned", None, "Average, cleaned labels as reference (check only)"),
              (fig.add_subplot(grid[1, 0:2]), "val", "robointer", "robointer (300 segments)"),
              (fig.add_subplot(grid[1, 2:4]), "val", "hdepic", "hdepic (1,000 segments)"),
              (fig.add_subplot(grid[1, 4:6]), "val", "galaxea", "galaxea (300 segments)")]
    for ax, folder, source, title in panels:
        style(ax)
        for run, label, color in RUNS:
            ys = []
            for st in steps:
                s = score_at(folder, run, st)
                ys.append(100 * (s["subset_avg"] if source is None else s["per_subset"][source]["acc"]))
            ax.plot(steps, ys, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
            ax.annotate(f"{ys[-1]:.1f}", (240, ys[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", color=TEXT, fontsize=9)
        ax.plot([0], [ys[0]], marker="o", markersize=8, color=CLEANED, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{ys[0]:.1f}", (0, ys[0]), xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", color=CLEANED, fontsize=9)
        ax.set_xticks(steps, ["start", "80", "160", "240"])
        ax.set_xlim(-55, 285)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.6, hi + 0.6)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10.5)
        ax.set_xlabel("GRPO step (start = SFT cleaned 12k)", color=MUTED, fontsize=9)
    first = panels[0][0]
    first.axhline(47.4, color=CLEANED, linewidth=1.2, linestyle=(0, (4, 3)))
    first.annotate("SFT cleaned 24k: 47.4", (0.02, 47.4), xycoords=("axes fraction", "data"), xytext=(0, 4),
                   textcoords="offset points", color=CLEANED, fontsize=9)
    first.set_ylabel("accuracy (%)", color=MUTED)
    panels[2][0].set_ylabel("accuracy (%)", color=MUTED)
    first.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.005, "Validation, 32B judge. 95% intervals are about ±3 points for the averages, "
             "±5 for robointer and galaxea, ±3 for hdepic, so small zigzags are noise.", color=MUTED, fontsize=8)
    fig.savefig(OUT / "grpo_validation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_grpo_wgo():
    """Left: WGO-Bench accuracy by subset. Right: % of labels that chain a second action."""
    from make_tables import two_actions, subset_of
    subsets = ["homer", "robointer_droid", "galaxea"]
    g = RESULTS / "grpo" / "wgo"
    models = [("base", RESULTS / "wgo", "zero-shot", ZERO_SHOT),
              ("cleaned_s0_12000", RESULTS / "wgo", "SFT cleaned 12k (start)", CLEANED),
              ("grpo_cleaned12k_s0_240", g, "GRPO without DS", NO_DS),
              ("grpo_cleaned12k_ds_s0_240", g, "GRPO with DS (selected)", GRPO)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [7, 5]})
    style(left)
    width = 0.2
    for i, (m, d, label, color) in enumerate(models):
        s = json.loads((d / f"score_{m}.json").read_text(encoding="utf-8"))
        xs = [j + (i - 1.5) * (width + 0.015) for j in range(len(subsets))]
        ys = [100 * s["per_subset"][k]["acc"] for k in subsets]
        left.bar(xs, ys, width=width, color=color, label=label)
        for x, y in zip(xs, ys):
            left.annotate(f"{y:.0f}", (x, y), xytext=(0, 3), textcoords="offset points", ha="center", color=TEXT, fontsize=8.5)
    left.set_xticks(range(len(subsets)), ["homer\n(egocentric, 470)", "robointer_droid\n(one arm, 150)",
                                          "galaxea\n(two arms, 123)"])
    left.set_ylim(0, 72)
    left.set_ylabel("accuracy (%)", color=MUTED)
    left.legend(frameon=False, loc="upper left", ncols=2, fontsize=9, labelcolor=TEXT)
    left.set_title("WGO-Bench by subset", loc="left", color=TEXT, fontsize=11)

    style(right)
    right.grid(axis="x", color=GRID, linewidth=0.8)
    right.grid(axis="y", visible=False)
    gold = rows(RESULTS / "wgo" / "judged_base.jsonl")
    series = [("WGO-Bench gold", [(r["id"], r["gold_label"]) for r in gold], TEXT, "|")] + \
             [(label, [(r["segment_id"], r["label"]) for r in rows(d / f"preds_{m}.jsonl")], color, "o")
              for m, d, label, color in models[1:]]
    for i, (label, pairs, color, marker) in enumerate(series):
        ys = [j + (i - 1.5) * 0.17 for j in range(len(subsets))]
        xs = []
        for k in subsets:
            labels = [t for sid, t in pairs if subset_of(sid) == k]
            xs.append(100 * sum(map(two_actions, labels)) / len(labels))
        right.scatter(xs, ys, color=color, marker=marker, s=160 if marker == "|" else 60, label=label,
                      linewidths=2 if marker == "|" else 1.5, edgecolors=None if marker == "|" else "white", zorder=3)
    right.set_yticks(range(len(subsets)), subsets)
    right.invert_yaxis()
    right.set_xlim(-2, 60)
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncols=2, fontsize=9, labelcolor=TEXT)
    right.set_title("Labels that chain a second action (%)", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "grpo_wgo.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_data_funnel():
    """How many segments each source keeps at each step, from the filter and split reports."""
    d = RESULTS / "data"
    hd = json.loads((d / "filter_hdepic.json").read_text(encoding="utf-8"))
    ri = json.loads((d / "filter_robointer.json").read_text(encoding="utf-8"))
    ga = json.loads((d / "filter_galaxea.json").read_text(encoding="utf-8"))
    sp = json.loads((d / "splits_report.json").read_text(encoding="utf-8"))
    rs, gs = sp["robointer_split_info"], sp["galaxea_split_info"]
    sources = [
        ("HD-EPIC (egocentric)", [("narrations read", hd["n_raw_segments"]),
                                  ("after filters", hd["n_eligible_after_filters"]),
                                  ("training pool", hd["n_train"])]),
        ("RoboInter-DROID (one arm)", [("subtasks read", ri["n_raw_substasks_read"]),
                                       ("after filters", ri["n_candidates"]),
                                       ("train side, after label cap", rs["n_train_after_cap"]),
                                       ("training pool", rs["n_train_final"])]),
        ("Galaxea (two arms)", [("after filters, 225 archives", ga["all_archives"]["segments"]),
                                ("in the 66 archives used", ga["chosen"]["segments"]),
                                ("train side, after label cap", gs["n_train_after_cap"]),
                                ("training pool", gs["n_train_final"])]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (title, steps) in zip(axes, sources):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        top = steps[0][1]
        for i, (name, n) in enumerate(steps):
            last = i == len(steps) - 1
            ax.barh(i, n, color=TEACHER if last else ZERO_SHOT, height=0.62)
            inside = n > 0.45 * top
            ax.annotate(f"{n:,}", (n, i), xytext=(-6 if inside else 5, 0), textcoords="offset points",
                        ha="right" if inside else "left", va="center",
                        color="white" if inside else TEXT, fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(steps)), [s[0] for s in steps])
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.08)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "data_funnel.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10})
    fig_data_funnel()
    fig_final_results()
    fig_validation_vs_wgo()
    fig_wgo_subsets()
    fig_label_form()
    fig_grpo_training()
    fig_grpo_validation()
    fig_grpo_wgo()
    print("figures written to", OUT)
