"""The rack task's evaluations, scored by phase and by tier, from the results they saved.

    python isaac/phases.py LABEL=DIR [LABEL=DIR ...] [--json out.json]

DIR: an evaluation of `eval_checkpoints.sh` (its s*/results.json; DIR/s0 for the 13 scenes of seed
1000 alone) or of `pi05_isaac.py` (its episode_*.json). Nothing is simulated again: every number comes from the final state, the highest
lift and the hand's nearest approach to the cap that the evaluation recorded.

Phases, each counted over all episodes:
  find    the hand's pinch point came within FIND_MM of the target's cap
  pick    the tube was lifted over 2 cm (the evaluation's `picked`)
  lift    ... and lifted to LIFT_M or more (the scripted controller lifts it about 14 cm)
  carry   at the end the tube stands upright (tilt under UPRIGHT_DEG) within PLACE_MM of the marked
          hole, in it or above it
  insert  at the end the tube is seated in the marked hole (the evaluation's `in_hole`)
  success in the hole and no other tube touched (the evaluation's `success`)

Tiers of the task, for comparing policies before any of them inserts: tier 1 = lift, tier 2 =
carry, tier 3 = insert. What became of the lifted tubes that were not carried: on the floor
(farther than 1 m from the hole), fallen (tilt over FALLEN_DEG), or standing elsewhere.
"""
import argparse
import glob
import json
import os

FIND_MM = 10.0
LIFT_M = 0.10
PLACE_MM = 5.0
UPRIGHT_DEG = 10.0
FALLEN_DEG = 30.0
PHASES = ("find", "pick", "lift", "carry", "insert", "success")


def load(path: str) -> list[dict]:
    results = []
    for f in sorted(glob.glob(os.path.join(path, "results.json")) + glob.glob(os.path.join(path, "s*", "results.json"))):
        results += json.load(open(f))["results"]
    if not results:
        results = [json.load(open(f)) for f in glob.glob(os.path.join(path, "episode_*.json"))]
        results.sort(key=lambda r: r["episode"])
    return results


def phases(r: dict) -> dict:
    lifted = r["picked"] and r["max_lift_m"] >= LIFT_M
    carried = r["hole_error_mm"] <= PLACE_MM and r["tilt_deg"] <= UPRIGHT_DEG
    return {"find": r["nearest_cap_mm"] <= FIND_MM, "pick": r["picked"], "lift": lifted,
            "carry": r["picked"] and carried, "insert": r["in_hole"], "success": r["success"]}


def fate(r: dict) -> str | None:
    """What became of a lifted tube that was not carried to the hole."""
    if not r["picked"] or phases(r)["carry"]:
        return None
    if r["hole_error_mm"] > 1000:
        return "floor"
    return "fallen" if r["tilt_deg"] > FALLEN_DEG else "elsewhere"


def median(values) -> float:
    """The upper median, as eval_checkpoints.sh reports it."""
    values = sorted(values)
    return values[len(values) // 2]


def score(results: list[dict]) -> dict:
    marks = [phases(r) for r in results]
    fates = [fate(r) for r in results]
    picked = [r for r in results if r["picked"] and r["hole_error_mm"] < 1000]
    return {"episodes": len(results), **{p: sum(m[p] for m in marks) for p in PHASES},
            "clean": sum(not r["touched_others"] for r in results),
            **{f: fates.count(f) for f in ("floor", "fallen", "elsewhere")},
            "cap_mm_median": median(r["nearest_cap_mm"] for r in results),
            "hole_mm_median_picked": median(r["hole_error_mm"] for r in picked) if picked else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="LABEL=DIR")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = {}
    for run in a.runs:
        label, path = run.split("=", 1)
        results = load(path)
        rows[label] = score(results)
    cols = ("episodes", *PHASES, "clean", "floor", "fallen", "elsewhere", "cap_mm_median", "hole_mm_median_picked")
    width = max(len(k) for k in rows) + 2
    print("".ljust(width) + " ".join(c[:9].rjust(9) for c in cols))
    for label, s in rows.items():
        print(label.ljust(width) + " ".join(str(s[c]).rjust(9) for c in cols))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
