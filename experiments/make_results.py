"""
Turn the run folders in results/ into the experimental design's tables and the main chart.

Reads every results/baseline_* and results/fedavg_* folder (made by experiments/run_phase3.py),
averages over whatever seeds exist, and writes:
  results/final_results.md                  Phase 2 grid, Phase 3 tables, LR vs NN, success criteria
  results/fig_federated_vs_hospital.png     main chart for the summary
  results/fig_hospital_gain.png             gain from joining, per hospital
  results/fig_learning_curves_label_skew.png

Phase 2: for each model and split, the E with the best validation F1 (seed 0) is "E used".
Phase 3: federated runs with that E, next to centralized and each hospital alone (test F1).

Run:  python -m experiments.make_results            (after run_phase3)
      python -m experiments.make_results --budget 25  (if you ran with a smaller budget)
      AI Disclosure: written with AI assistance
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

SPLITS = ["iid", "label_skew", "size_skew"]
MODELS = ["lr", "nn"]
MODEL_NAME = {"lr": "Logistic regression", "nn": "Neural network"}
N_HOSPITALS = 4


def load_runs(budget):
    """Returns (baselines, federated): dicts keyed by run settings, values are lists over seeds."""
    base = defaultdict(list)      # (model, where) -> [summary, ...]  where = "centralized" or (split, h)
    fed = defaultdict(list)       # (model, split, E) -> [summary + config, ...]
    for path in glob.glob(os.path.join("results", "baseline_*", "summary.json")):
        s = json.load(open(path))
        c = s["config"]
        if c["epochs"] != budget:
            continue
        where = "centralized" if c["setting"] == "centralized" else (c["mode"], c["hospital"])
        base[(c["model"], where)].append(s)
    for path in glob.glob(os.path.join("results", "fedavg_*", "summary.json")):
        folder = os.path.dirname(path)
        c = json.load(open(os.path.join(folder, "config.json")))
        if c.get("algo", "fedavg") != "fedavg" or c["E"] * c["rounds"] != budget:
            continue
        s = json.load(open(path))
        s["seed"] = c["seed"]
        fed[(c["model"], c["mode"], c["E"])].append(s)
    return base, fed


def mean(rows, key):
    vals = [r[key] for r in rows]
    return float(np.mean(vals)) if vals else float("nan")


def fmt(x, digits=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def choose_E(fed, model, split):
    """Best E by validation F1 at seed 0 (Phase 2). Falls back to any seed if 0 is missing."""
    options = {}
    for (m, sp, E), rows in fed.items():
        if m == model and sp == split:
            seed0 = [r for r in rows if r["seed"] == 0] or rows
            options[E] = mean(seed0, "best_val_f1")
    return max(options, key=options.get) if options else None


def per_seed(rows):
    return {r.get("seed", r.get("config", {}).get("seed")): r for r in rows}


def build(budget):
    base, fed = load_runs(budget)
    lines = [f"# Final results\n",
             f"Made by `python -m experiments.make_results --budget {budget}`. "
             "Every number is the average over the seeds that were run; `n` is the number of seeds.\n"]
    chart = {}          # model -> split -> dict of numbers for the figure

    # ---------------- Phase 2
    lines.append("## Phase 2: validation F1 of federated training for each E (seed 0)\n")
    for model in MODELS:
        Es = sorted({E for (m, _, E) in fed if m == model})
        if not Es:
            continue
        lines.append(f"**{MODEL_NAME[model]}**\n")
        lines.append("| Split | " + " | ".join(f"E = {E} ({budget // E} rounds)" for E in Es) + " | Best E |")
        lines.append("|---|" + "---|" * (len(Es) + 1))
        for split in SPLITS:
            cells = []
            for E in Es:
                rows = [r for r in fed.get((model, split, E), []) if r["seed"] == 0]
                cells.append(fmt(mean(rows, "best_val_f1")) if rows else "–")
            lines.append(f"| {split} | " + " | ".join(cells) + f" | {choose_E(fed, model, split) or '–'} |")
        lines.append("")

    # ---------------- Phase 3
    lines.append("## Phase 3: test F1 (main comparison)\n")
    criteria = []
    for model in MODELS:
        cen = base.get((model, "centralized"), [])
        if not cen and not any(m == model for (m, *_ ) in fed):
            continue
        cen_f1 = mean(cen, "test_f1")
        lines.append(f"**{MODEL_NAME[model]}** (centralized test F1 {fmt(cen_f1)}, AUC "
                     f"{fmt(mean(cen, 'test_auc'))}, n = {len(cen)})\n")
        lines.append("| Split | E used | Centralized | Federated | H0 | H1 | H2 | H3 | Avg hospital "
                     "| Fed − avg | Hospitals helped | n |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        chart[model] = {}
        for split in SPLITS:
            E = choose_E(fed, model, split)
            fed_rows = fed.get((model, split, E), []) if E else []
            hosp = [base.get((model, (split, h)), []) for h in range(N_HOSPITALS)]
            fed_f1 = mean(fed_rows, "test_f1")
            h_f1 = [mean(r, "test_f1") for r in hosp]
            avg_h = float(np.nanmean(h_f1)) if not all(np.isnan(h_f1)) else float("nan")
            helped = sum(1 for x in h_f1 if not np.isnan(x) and not np.isnan(fed_f1) and fed_f1 > x)
            n = min([len(fed_rows)] + [len(r) for r in hosp])
            lines.append(f"| {split} | {E or '–'} | {fmt(cen_f1)} | **{fmt(fed_f1)}** | "
                         + " | ".join(fmt(x) for x in h_f1)
                         + f" | {fmt(avg_h)} | {fmt(fed_f1 - avg_h, 3)} | {helped}/4 | {n} |")
            chart[model][split] = {"fed": fed_f1, "hosp": h_f1, "cen": cen_f1}

            # success criteria, per seed where both sides exist
            fed_by_seed = per_seed(fed_rows)
            gaps = []
            for seed, fr in fed_by_seed.items():
                hs = [per_seed(r).get(seed) for r in hosp]
                if all(hs):
                    gaps.append(fr["test_f1"] - np.mean([x["test_f1"] for x in hs]))
            if split != "iid":
                ok = bool(gaps) and all(g >= 0.02 for g in gaps)
                criteria.append(f"- {MODEL_NAME[model]}, {split}: federated beats the average hospital by "
                                f"≥ 0.02 on every seed: **{'PASS' if ok else 'FAIL'}** "
                                f"(gaps {', '.join(f'{g:+.3f}' for g in gaps) or 'none yet'})")
            close = not np.isnan(fed_f1) and not np.isnan(cen_f1) and fed_f1 >= cen_f1 - 0.05
            criteria.append(f"- {MODEL_NAME[model]}, {split}: federated within 0.05 of centralized: "
                            f"**{'PASS' if close else 'FAIL'}** ({fmt(fed_f1)} vs {fmt(cen_f1)})")
        lines.append("")

    # AUC table
    lines.append("## Phase 3: test AUC\n")
    lines.append("| Model | Split | Centralized | Federated | H0 | H1 | H2 | H3 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for split in SPLITS:
            E = choose_E(fed, model, split)
            fr = fed.get((model, split, E), []) if E else []
            hs = [mean(base.get((model, (split, h)), []), "test_auc") for h in range(N_HOSPITALS)]
            lines.append(f"| {model} | {split} | {fmt(mean(base.get((model, 'centralized'), []), 'test_auc'))} "
                         f"| {fmt(mean(fr, 'test_auc'))} | " + " | ".join(fmt(x) for x in hs) + " |")
    lines.append("")

    # ---------------- LR vs NN
    lines.append("## Model comparison (LR vs NN)\n")
    lines.append("| Measure | LR | NN |")
    lines.append("|---|---|---|")
    cen = {m: base.get((m, "centralized"), []) for m in MODELS}
    def first(m, k):
        return cen[m][0][k] if cen[m] else None
    lines.append(f"| Number of weights | {first('lr', 'n_weights') or '–'} | {first('nn', 'n_weights') or '–'} |")
    kb = {m: (first(m, 'weight_bytes') or 0) / 1024 for m in MODELS}
    lines.append(f"| Size of the weights sent per round | {kb['lr']:.1f} KB | {kb['nn']:.1f} KB |")
    lines.append(f"| Training time per epoch (centralized) | "
                 f"{fmt(mean(cen['lr'], 'mean_train_seconds_per_epoch'), 1)} s | "
                 f"{fmt(mean(cen['nn'], 'mean_train_seconds_per_epoch'), 1)} s |")
    lines.append(f"| Centralized test F1 | {fmt(mean(cen['lr'], 'test_f1'))} | {fmt(mean(cen['nn'], 'test_f1'))} |")
    for split in SPLITS:
        vals = [fmt(chart.get(m, {}).get(split, {}).get("fed", float('nan'))) for m in MODELS]
        lines.append(f"| Federated test F1, {split} | {vals[0]} | {vals[1]} |")
    lines.append("")

    lines.append("## Success criteria\n")
    lines += criteria or ["- not enough runs yet"]
    lines.append("")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "final_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("\nsaved results/final_results.md")
    if chart:
        make_chart(chart)
        make_gain_chart(chart)
        make_learning_curves(budget, {m: choose_E(fed, m, "label_skew") for m in chart})


def make_chart(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    FED, HOSP, CEN = "#257de0", "#b3b3b3", "#191919"
    labels = {"iid": "iid", "label_skew": "label skew", "size_skew": "size skew"}

    models = [m for m in MODELS if m in chart]
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 3.0), sharey=True,
                             squeeze=False)
    plt.rcParams.update({"font.size": 9})
    bar_w, gap = 0.15, 0.03
    for ax, model in zip(axes[0], models):
        for i, split in enumerate(SPLITS):
            d = chart[model].get(split)
            if not d:
                continue
            xs = [i - 2.5 * (bar_w + gap) + k * (bar_w + gap) for k in range(5)]
            for k, v in enumerate(d["hosp"]):
                if not np.isnan(v):
                    ax.bar(xs[k], v, bar_w, color=HOSP, zorder=2)
                ax.text(xs[k], -0.02, f"H{k}", ha="center", va="top", fontsize=6.5, color=TEXT2)
            if not np.isnan(d["fed"]):
                ax.bar(xs[4], d["fed"], bar_w, color=FED, zorder=2)
                ax.text(xs[4], d["fed"] + 0.015, f"{d['fed']:.2f}", ha="center", va="bottom",
                        fontsize=7.5, color=TEXT, fontweight="bold", zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            ax.text(xs[4], -0.02, "Fed", ha="center", va="top", fontsize=6.5, color=TEXT,
                    fontweight="bold")
        cen = chart[model][SPLITS[0]]["cen"] if chart[model] else float("nan")
        title = MODEL_NAME[model]
        if not np.isnan(cen):
            ax.axhline(cen, color=CEN, lw=1.2, ls=(0, (4, 3)), zorder=3)
            title += f"   (centralized F1 {cen:.2f})"
        ax.set_xticks(range(len(SPLITS)))
        ax.set_xticklabels([labels[s] for s in SPLITS], color=TEXT)
        ax.tick_params(axis="x", pad=14)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(colors=TEXT2, length=0)
    axes[0][0].set_ylabel("Test F1 (tumor)", color=TEXT)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=HOSP, label="Each hospital alone"),
               Patch(color=FED, label="Federated (FedAvg)"),
               Line2D([0], [0], color=CEN, lw=1.2, ls=(0, (4, 3)), label="Centralized (all data)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join("results", "fig_federated_vs_hospital.png")
    fig.savefig(out, dpi=220, facecolor="white")
    print(f"saved {out}")


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666", length=0)


def make_gain_chart(chart):
    """How much each hospital gains (or loses) in test F1 by using the federated model
    instead of the model it trained alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    GAIN, LOSS = "#257de0", "#f47230"
    labels = {"iid": "iid", "label_skew": "label skew", "size_skew": "size skew"}
    models = list(chart)
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 2.8), sharey=True,
                             squeeze=False)
    bar_w, gap = 0.18, 0.03
    lim = 0.05
    for ax, model in zip(axes[0], models):
        for i, split in enumerate(SPLITS):
            d = chart[model].get(split)
            if not d or np.isnan(d["fed"]):
                continue
            xs = [i - 1.5 * (bar_w + gap) + k * (bar_w + gap) for k in range(N_HOSPITALS)]
            for k, alone in enumerate(d["hosp"]):
                ax.text(xs[k], -0.0, "", ha="center")
                if np.isnan(alone):
                    continue
                g = d["fed"] - alone
                lim = max(lim, abs(g))
                ax.bar(xs[k], g, bar_w, color=GAIN if g >= 0 else LOSS, zorder=2)
                ax.text(xs[k], g + (0.012 if g >= 0 else -0.012), f"H{k}", ha="center",
                        va="bottom" if g >= 0 else "top", fontsize=6.5, color=TEXT2)
        ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        ax.set_xticks(range(len(SPLITS)))
        ax.set_xticklabels([labels[s] for s in SPLITS], color=TEXT)
        ax.set_title(MODEL_NAME[model], fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        _style(ax)
        ax.spines["bottom"].set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(-lim * 1.25, lim * 1.25)
    axes[0][0].set_ylabel("Test F1 gain from joining", color=TEXT)
    fig.legend(handles=[Patch(color=GAIN, label="Hospital does better with the federated model"),
                        Patch(color=LOSS, label="Hospital does better alone")],
               loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = os.path.join("results", "fig_hospital_gain.png")
    fig.savefig(out, dpi=220, facecolor="white")
    print(f"saved {out}")


def make_learning_curves(budget, E_used, split="label_skew", seed=0):
    """Validation F1 as training goes on, label skew, seed 0: the federated model next to
    each hospital alone. x = epochs of training each hospital has done (round x E)."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    FED = "#257de0"
    GRAYS = ["#5c5c5c", "#7d7d7d", "#a0a0a0", "#c2c2c2"]
    models = [m for m in E_used if E_used[m]]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 2.9), sharey=True,
                             squeeze=False)
    drew = False
    for ax, model in zip(axes[0], models):
        E = E_used[model]
        lr = 0.001 if model == "lr" else 0.01
        ends = []
        for k in range(N_HOSPITALS):
            path = os.path.join("results", f"baseline_{model}_hospital{k}_{split}_ep{budget}_lr{lr}_s{seed}",
                                "history.json")
            if not os.path.exists(path):
                continue
            h = json.load(open(path))
            x = [r["epoch"] for r in h]
            y = [r["val_f1"] for r in h]
            ax.plot(x, y, color=GRAYS[k], lw=1.4, zorder=2)
            ends.append([y[-1], f"H{k}", GRAYS[k], x[-1]])
        path = os.path.join("results", f"fedavg_{split}_{model}_E{E}_R{budget // E}_lr{lr}_s{seed}",
                            "rounds.csv")
        if os.path.exists(path):
            rows = list(csv.DictReader(open(path)))
            x = [int(r["round"]) * E for r in rows]
            y = [float(r["val_f1"]) for r in rows]
            ax.plot(x, y, color=FED, lw=2.2, zorder=3)
            ends.append([y[-1], "Federated", FED, x[-1]])
            drew = True
        # direct labels at the line ends: spread apart around the real end values
        # (so each label stays as close to its own line as possible), with a thin
        # connector from the line end to its label
        ends.sort()
        ys = [e[0] for e in ends]
        gap = 0.05
        for _ in range(200):
            moved = False
            for j in range(1, len(ys)):
                d = ys[j] - ys[j - 1]
                if d < gap:
                    push = (gap - d) / 2
                    ys[j - 1] -= push
                    ys[j] += push
                    moved = True
            ys = [min(max(y, 0.02), 0.98) for y in ys]
            if not moved:
                break
        x_lab = budget * 1.06
        for (yv, name, color, xv), yl in zip(ends, ys):
            ax.plot([xv, x_lab - budget * 0.01], [yv, yl], color=color, lw=0.6, zorder=1)
            ax.text(x_lab, yl, name, va="center", fontsize=7,
                    color=TEXT if name == "Federated" else TEXT2,
                    fontweight="bold" if name == "Federated" else "normal")
        ax.set_title(f"{MODEL_NAME[model]}, label skew", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Epochs of training per hospital", color=TEXT, fontsize=8)
        ax.set_xlim(0, budget * 1.25)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        _style(ax)
    axes[0][0].set_ylabel("Validation F1", color=TEXT)
    if drew:
        fig.tight_layout()
        out = os.path.join("results", f"fig_learning_curves_{split}.png")
        fig.savefig(out, dpi=220, facecolor="white")
        print(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build the final tables and chart from results/")
    p.add_argument("--budget", type=int, default=50, help="epoch budget the runs used")
    build(p.parse_args().budget)