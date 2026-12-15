"""The v6 learning-rate probes side by side, and the one that goes on to 20000 steps.

    python3 isaac/lr_probe.py            # the table, from what is there so far
    python3 isaac/lr_probe.py --choose   # prints "<exp>|<--lr x>" for the chain (isaac/build/chain_v6e.sh)

The same data and 4000 steps at three peak learning rates. Per arm, three kinds of evidence:

  training    loss at 500 / 1000 / 2000 / 4000 (mean of the 5 logs up to that step) and the
              largest gradient norm: is the run stable, how fast does it fit.
  held out    holdout_error.py on the 30 demonstrations kept out of training: arm error of the
              8 actions the client runs (mrad), all of them and the last third of the episode
              (carry and insertion); `still`: the same for a policy that does not move.
  rollouts    the 52 evaluation episodes (eval_checkpoints.sh, touch on): lifted, lifted over
              10 cm, nearest cap, clean, in the hole, in another hole, success.

Choice (`choose`), in this order:
  1. out: an arm whose loss is not finite. A loss at 4000 more than twice the best arm's is
     only pointed out: the loss barely moved while v5 learnt to grasp, the rollouts say more.
  2. most tubes lifted, if it leads by LIFT_NOISE or more: on 52 episodes two arms at about 20 %
     differ by 4 episodes of standard error, and v5's step 4000 gave 4 and 7 on two runs.
  3. else, among the arms within LIFT_NOISE of the most lifted: the hand closest to the cap
     (median), if by more than CAP_NOISE (the same v5 checkpoint: 26.9 and 24.8 mm).
  4. else the lowest held-out arm error; then the lower learning rate.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
ARMS = {"lora_v6": (2.5e-5, ""), "lora_v6_lr1e-4": (1e-4, "--lr 1e-4"), "lora_v6_lr5e-4": (5e-4, "--lr 5e-4")}
STEP = 4000
MARKS = (500, 1000, 2000, 4000)
LIFT_NOISE = 8   # episodes of 52: about two standard errors of a difference
CAP_NOISE = 3.0  # mm, nearest-cap median
LINE = re.compile(r"Step (\d+): grad_norm=([\w.+-]+), loss=([\w.+-]+)")


def curve(exp: str) -> dict:
    """step -> (grad_norm, loss), from every run of the arm (restarts included)."""
    out = {}
    for f in sorted(glob.glob(f"{BUILD}/train_{exp}.r*.steps")):
        for m in LINE.finditer(open(f).read()):
            out[int(m[1])] = (float(m[2]), float(m[3]))
    return out


def arm(exp: str) -> dict:
    a = {"exp": exp, "lr": ARMS[exp][0] if exp in ARMS else None}
    c = curve(exp)
    if c:
        a["last_step"] = max(c)
        a["finite"] = all(math.isfinite(v) for pair in c.values() for v in pair)
        a["grad_max"] = max(g for g, _ in c.values())
        for mark in MARKS:
            window = [c[s][1] for s in c if mark - 250 < s <= mark]
            if window and max(c) >= mark - 50:
                a[f"loss_{mark}"] = sum(window) / len(window)
    out = f"{BUILD}/eval_{exp}_{STEP}"
    if os.path.exists(f"{out}/holdout.json"):
        a["holdout"] = json.load(open(f"{out}/holdout.json"))
    if os.path.exists(f"{out}/summary.json"):
        a["eval"] = json.load(open(f"{out}/summary.json"))
        rs = [r for f in sorted(glob.glob(f"{out}/s*/results.json")) for r in json.load(open(f))["results"]]
        a["eval"]["high"] = sum(r["max_lift_m"] > 0.10 for r in rs)
    return a


def choose(arms: list[dict]) -> tuple[dict | None, list[str]]:
    why = []
    done = [a for a in arms if "eval" in a]
    finals = [a[f"loss_{STEP}"] for a in done if f"loss_{STEP}" in a and a.get("finite", True)]
    for a in list(done):
        if not a.get("finite", True):
            why.append(f"{a['exp']}: out, its loss is not finite")
            done.remove(a)
        elif finals and a.get(f"loss_{STEP}", 0) > 2 * min(finals):
            why.append(f"{a['exp']}: loss at {STEP} more than twice the best arm's (kept)")
    if not done:
        return None, why
    if len(done) == 1:
        return done[0], why + [f"{done[0]['exp']}: the only arm evaluated so far"]
    top = max(a["eval"]["picked"] for a in done)
    close = [a for a in done if a["eval"]["picked"] > top - LIFT_NOISE]
    if len(close) == 1:
        return close[0], why + [f"{close[0]['exp']}: lifted {top}, at least {LIFT_NOISE} more than any other arm"]
    why.append("lifted: " + ", ".join(f"{a['exp']} {a['eval']['picked']}" for a in close) + f" are within {LIFT_NOISE} episodes, not told apart")
    cap = min(a["eval"].get("nearest_cap_mm_median", math.inf) for a in close)
    near = [a for a in close if a["eval"].get("nearest_cap_mm_median", math.inf) <= cap + CAP_NOISE]
    if len(near) == 1:
        return near[0], why + [f"{near[0]['exp']}: nearest cap {cap} mm, more than {CAP_NOISE} mm closer than the others"]
    why.append("nearest cap: " + ", ".join(f"{a['exp']} {a['eval'].get('nearest_cap_mm_median')}" for a in near) + f" mm are within {CAP_NOISE} mm")
    if all("holdout" in a for a in near):
        best = min(near, key=lambda a: (a["holdout"]["arm_mrad_8"], a["lr"]))
        return best, why + [f"{best['exp']}: lowest held-out arm error, {best['holdout']['arm_mrad_8']} mrad"]
    best = min(near, key=lambda a: a["lr"])
    return best, why + [f"{best['exp']}: no held-out error for every arm, the lowest learning rate"]


def table(arms: list[dict]) -> str:
    def f(v, fmt="{:.4f}"):
        return "-" if v is None else fmt.format(v)

    head = ("arm | lr | last step | loss 500 | 1000 | 2000 | 4000 | grad max | held out 8 / 16 / last third / still (mrad) | "
            "lifted | over 10 cm | nearest cap | within 10 mm | clean | in hole | other hole | success")
    lines = [head, " | ".join("---" for _ in head.split(" | "))]
    for a in arms:
        h, e = a.get("holdout"), a.get("eval")
        lines.append(" | ".join([
            a["exp"], f(a["lr"], "{:g}"), f(a.get("last_step"), "{}"), *(f(a.get(f"loss_{m}")) for m in MARKS), f(a.get("grad_max"), "{:.2f}"),
            f"{h['arm_mrad_8']} / {h['arm_mrad_16']} / {h['arm_mrad_8_thirds'][2]} / {h['still_mrad_8']}" if h else "-",
            *(f(e.get(k) if e else None, "{}") for k in ("picked", "high", "nearest_cap_mm_median", "within_10mm", "clean", "in_hole", "other_hole", "success"))]))
    return "\n".join(lines)


def main() -> None:
    arms = [arm(exp) for exp in ARMS]
    best, why = choose(arms)
    if "--choose" in sys.argv:
        if best:
            print(f"{best['exp']}|{ARMS[best['exp']][1]}")
        return
    print(table(arms))
    print("\n".join(why) if why else "no arm evaluated yet")


if __name__ == "__main__":
    main()
