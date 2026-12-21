"""Figures of the technical report (docs/report/report.html) from data.json, phases.json and the
v8 and v9 training logs. Synthetic data only: MuJoCo simulation and scripted demonstrations.

    uv run --no-project --with matplotlib python docs/report/make_figures.py
"""
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
DATA = json.loads((HERE / "data.json").read_text())
PHASES = json.loads((HERE / "phases.json").read_text())
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# Okabe-Ito, colour-blind safe; one colour per run, the same in every figure
COLOR = {"v5 (lr 2.5e-5)": "#E69F00", "v6 (lr 1e-4)": "#0072B2", "v7r (lr 1e-4)": "#009E73",
         "v8 (lr 1e-4)": "#D55E00", "v6 probe 5e-4": "#CC79A7", "v6 probe 2.5e-5": "#56B4E9",
         "v9 (lr 1e-4, 30k)": "#000000"}
MARK = {"v5 (lr 2.5e-5)": "s", "v6 (lr 1e-4)": "o", "v7r (lr 1e-4)": "^", "v8 (lr 1e-4)": "D",
        "v6 probe 5e-4": "x", "v6 probe 2.5e-5": "+", "v9 (lr 1e-4, 30k)": "*"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.5, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def log(name: str):
    path = HERE / name
    if not path.exists():
        return []
    pat = re.compile(r"Step (\d+): grad_norm=[0-9.e+-]+, loss=([0-9.e+-]+)")
    return sorted({(int(m[1]), float(m[2])) for m in pat.finditer(path.read_text())})


def fig_loss():
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for run, pts in DATA["loss_sparse"].items():
        x, y = zip(*pts)
        ls = ":" if "probe" in run else "-"
        ax.plot(x, y, ls, color=COLOR[run], marker=MARK[run], ms=4, lw=0.8, label=run)
    dense = log("loss_v8_from12000.txt")
    if dense:
        x, y = zip(*dense)
        ax.plot(x, y, "-", color=COLOR["v8 (lr 1e-4)"], lw=0.6, alpha=0.6,
                label="v8, log completo dal passo 12 000")
    dense = [(s, v) for s, v in log("loss_v9.txt") if s >= 500]  # the first 500: warm-up, loss 0.5 .. 0.03
    if dense:
        x, y = zip(*dense)
        ax.plot(x, y, "-", color=COLOR["v9 (lr 1e-4, 30k)"], lw=0.6, alpha=0.75, label="v9, log completo")
    ax.set_yscale("log")
    ax.set_xlabel("passo di training")
    ax.set_ylabel("loss di training (flow matching, scala log)")
    ax.set_xlim(0, 30500)
    ax.legend(ncol=2, fontsize=7.5)
    fig.savefig(FIG / "fig_loss.png")
    plt.close(fig)


def fig_closed_loop():
    panels = [("picked", "provette prese (su 52)"), ("in_hole", "provette nel foro giusto (su 52)"),
              ("cap_mm", "distanza minima pinza-tappo,\nmediana (mm)"),
              ("holdout_mrad", "errore braccio su hold-out (mrad)\n(v6-v8: hold-out v6; v9: il suo)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        for run, d in DATA["closed_loop"].items():
            pts = [(s, v) for s, v in zip(d["step"], d[key]) if v is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=COLOR[run], marker=MARK[run], ms=4, label=run)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 31000)
    for ax in axes[1]:
        ax.set_xlabel("checkpoint (passo di training)")
    axes[0, 0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_closed_loop.png")
    plt.close(fig)


def fig_phases():
    stages = ["find", "pick", "lift", "carry", "insert", "success"]
    runs = [(k, k.split("@")[0]) for k in ("v6_lr1e-4@19999", "v7r@19999", "v8@19999", "v9@29999") if k in PHASES]
    names = {"v6_lr1e-4": "v6 (lr 1e-4)", "v7r": "v7r (lr 1e-4)", "v8": "v8 (lr 1e-4)", "v9": "v9 (lr 1e-4, 30k)"}
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    width = 0.8 / max(len(runs), 1)
    for i, (key, v) in enumerate(runs):
        run = names.get(v, v)
        vals = [PHASES[key][s] for s in stages]
        xs = [j + (i - (len(runs) - 1) / 2) * width for j in range(len(stages))]
        step = key.split("@")[1]
        bars = ax.bar(xs, vals, width * 0.92, color=COLOR.get(run, "#999999"),
                      label=f"{run}, passo {step[:-3]} {step[-3:]}")
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.4, str(val), ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(["trova\n(tappo ≤ 10 mm)", "presa\n(> 2 cm)", "sollevata\n(≥ 10 cm)",
                        "portata\n(≤ 5 mm, ≤ 10°)", "inserita\n(nel foro)", "successo\n(senza contatti)"], fontsize=7.5)
    ax.set_ylabel("episodi (su 52)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5)
    fig.savefig(FIG / "fig_phases.png")
    plt.close(fig)


def lr(step, peak, decay=30_000, warmup=1000):
    end = peak / 10
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    t = min(step, decay)
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * (t - warmup) / (decay - warmup)))


def fig_lr():
    steps = range(0, 50_001, 100)
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.plot(steps, [lr(s, 2.5e-5) for s in steps], color=COLOR["v5 (lr 2.5e-5)"], label="default openpi, picco 2,5e-5 (v1-v5)")
    ax.plot(steps, [lr(s, 1e-4) for s in steps], color=COLOR["v6 (lr 1e-4)"], label="picco 1e-4, decay 30 000 (v6-v9)")
    ax.plot(steps, [lr(s, 1e-4, 50_000) for s in steps], "--", color="#555555", label="picco 1e-4, decay 50 000 (--decay 50000)")
    ax.axvline(20_000, color="#999999", lw=0.8, ls=":")
    ax.text(20_300, 9.8e-5, "fine dei training v5-v8", fontsize=7, color="#555555", va="top")
    ax.axvline(30_000, color="#999999", lw=0.8, ls=":")
    ax.text(30_300, 8.6e-5, "fine di v9", fontsize=7, color="#555555", va="top")
    ax.set_xlabel("passo di training")
    ax.set_ylabel("learning rate")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.savefig(FIG / "fig_lr.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_loss()
    fig_closed_loop()
    fig_phases()
    fig_lr()
    print("figures in", FIG)
