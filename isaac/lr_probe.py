"""The v6 learning-rate probes side by side, and the one that goes on to 20000 steps.

    python3 isaac/lr_probe.py            # the table, from what is there so far
    python3 isaac/lr_probe.py --choose   # prints "<exp>|<--lr x>" for the chain (isaac/build/chain_v6s.sh on rbsn-ws)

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
     (median), if by more than CAP_NOISE (the same v5 checkpoint: 26.9 and 24.8 mm) and if it
     is also closer episode by episode: the arms run the same 52 scenes, a sign test on them
     has to give p < SIGN_P. The median alone is not enough: the 5e-4 checkpoint evaluated
     twice gave 115.4 and 98.4 mm (added 15 Dec, after that second evaluation).
  4. else the lowest held-out arm error, which repeats (26.58 and 26.59 mrad on those two
     evaluations); then the lower learning rate.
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
SIGN_P = 0.05    # two-sided sign test on the episodes two arms share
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
        a["caps"] = {(r["spec"]["seed"], r["episode"]): r["nearest_cap_mm"] for r in rs if "nearest_cap_mm" in r}
    return a


def sign_test(a: dict, b: dict) -> tuple[int, int, float]:
    """Episodes both arms ran where a's hand came closer to the cap than b's, of how many, two-sided p."""
    shared = [k for k in a.get("caps", {}) if k in b.get("caps", {}) and a["caps"][k] != b["caps"][k]]
    wins, n = sum(a["caps"][k] < b["caps"][k] for k in shared), len(shared)
    tail = sum(math.comb(n, i) for i in range(max(wins, n - wins), n + 1)) / 2 ** n if n else 1.0
    return wins, n, min(1.0, 2 * tail)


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
    median = lambda a: a["eval"].get("nearest_cap_mm_median", math.inf)  # noqa: E731
    first = min(close, key=median)
    near = [first]
    for a in close:
        if a is first:
            continue
        wins, n, p = sign_test(first, a)
        if median(a) <= median(first) + CAP_NOISE:
            near.append(a)
            why.append(f"nearest cap: {a['exp']} {median(a)} mm is within {CAP_NOISE} mm of {first['exp']} {median(first)} mm")
        elif p >= SIGN_P:
            near.append(a)
            why.append(f"nearest cap: {first['exp']} {median(first)} mm against {a['exp']} {median(a)} mm, but closer in only "
                       f"{wins} of the {n} episodes they share (sign test p = {p:.2f}): not told apart")
        else:
            why.append(f"nearest cap: {first['exp']} {median(first)} mm against {a['exp']} {median(a)} mm, closer in {wins} of {n} episodes (p = {p:.3f})")
    if len(near) == 1:
        return first, why + [f"{first['exp']}: the hand closest to the cap"]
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
