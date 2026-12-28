"""Domain randomization of the rack task (v7r): what the sim2sim run in Isaac Sim found the policy
depends on, drawn per episode on top of rack_task.sample_spec's own ranges.

Isaac Sim against MuJoCo (isaac/README.md, "The same task in Isaac Sim"):
- the approach to the cap is lost to the images: 14 grey levels apart, mostly shadows, which openpi's
  colour jitter does not cover. Here: the direction, strength and shadows of MuJoCo's three lights and
  of the headlight;
- the lift and the insertion are lost to the contacts: PhysX's rigid contacts carry the tube 3-6 deg
  tilted, and it lands on the rack's top bars. MuJoCo's tube / rack contacts are soft (solref 0.02:
  a 20 ms time constant), so a tube a little off slides into its hole. Here: the stiffness of the
  hand / cap contact and of the tube / rack contacts, down to a time constant of 4 ms;
- and what the research summary put first after that (the ranges are estimates, not measured):
  the tube's mass, the arm's joint damping, friction loss and armature, a command latency of 0 to 2
  control periods (0 to 67 ms).

`sample(rng)` draws the parameters (a dict, kept in the episode's spec under "rand"), `apply(m, rand,
body)` writes them into a compiled MuJoCo model before its MjData is made; the latency is applied by
rack_task.Scene.step. rack_task.sample_spec(..., rand=True) draws them last, from a generator of
their own, so that the rest of a spec is that of the same seed without randomization.

Locally, 40 scripted episodes of the v7 recipe (seed 7): 33 kept without, 20 with. Reset to nominal
one group at a time: the tube / rack contacts 29, latency 25, mass and damping 24, the hand's
contacts 17. The kept share is about even over the rack's stiffness (5/12, 7/13, 8/15 from stiff to
soft): the kept demonstrations still cover it.
"""

from __future__ import annotations

import mujoco
import numpy as np

# contacts: MuJoCo's solref time constant (s) and solimp's dmin / dmax, log-uniform / uniform;
# the model's own values are hand / cap 0.005, (0.95, 0.99); tube / rack 0.02, (0.9, 0.95)
HAND_TIMECONST = (0.002, 0.01)
HAND_DMIN, HAND_DMAX = (0.9, 0.97), (0.97, 0.995)
RACK_TIMECONST = (0.004, 0.02)
RACK_DMIN, RACK_DMAX = (0.9, 0.97), (0.95, 0.99)
# v11 ("rigid"): the tube / rack contacts stiff only. A round-bottomed tube finds its hole with stiff
# contacts too (the flat one needed the soft ones: 12 of 40 scripted episodes kept at 4 ms, 36 round),
# and glass on polypropylene is nothing like a 20 ms spring. 4 ms is the stiffest the 1/600 s step takes.
RACK_TIMECONST_RIGID = (0.004, 0.008)
RACK_RIGID = (0.005, (0.95, 0.99))  # without randomization: the hand / cap contact's own values
MASS = (0.8, 1.2)  # x the target tube's mass (its liquid is drawn by the spec's seed)
DAMPING = (0.7, 1.3)  # x the arm's joint damping, friction loss and armature, each drawn
LATENCY = (0, 2)  # control periods (30 Hz) between a command and the motors, inclusive
# lights: each of the model's lights turned about the vertical and tilted, its strength scaled;
# the second and the third cast shadows with this probability (the first always does)
LIGHT_TURN = 60.0  # deg, about the vertical
LIGHT_TILT = 15.0  # deg, of the elevation
LIGHT_SCALE = (0.6, 1.4)
SHADOW_P = 0.3
HEADLIGHT_SCALE = (0.5, 1.5)
# the shadow map of the turned lights: with MuJoCo's defaults (shadowclip 1 of the model's 2.6 m
# extent, a 4096 map) about 1 randomized episode in 5 had floor and wall covered with isolated
# dark dots (shadow acne; h2d_openpi.speckle 5 .. 37 per mille against v6's 2 .. 3.6). A smaller
# shadow volume and a larger map take them away (6.4 .. 6.9 -> 1.7 .. 2.1 on three such episodes);
# the renderer reads both when it is made, after apply
SHADOW_CLIP = 0.3
SHADOW_SIZE = 8192


def sample(rng: np.random.Generator, lights: int = 3, rigid: bool = False) -> dict:
    def log_uniform(r):
        return float(np.exp(rng.uniform(*np.log(r))))

    return {
        "hand_solref": round(log_uniform(HAND_TIMECONST), 4),
        "hand_solimp": [round(float(rng.uniform(*HAND_DMIN)), 3), round(float(rng.uniform(*HAND_DMAX)), 3)],
        "rack_solref": round(log_uniform(RACK_TIMECONST_RIGID if rigid else RACK_TIMECONST), 4),
        "rack_solimp": [round(float(rng.uniform(*RACK_DMIN)), 3), round(float(rng.uniform(*RACK_DMAX)), 3)],
        "tube_mass": round(float(rng.uniform(*MASS)), 3),
        "damping": round(float(rng.uniform(*DAMPING)), 3),
        "frictionloss": round(float(rng.uniform(*DAMPING)), 3),
        "armature": round(float(rng.uniform(*DAMPING)), 3),
        "latency": int(rng.integers(LATENCY[0], LATENCY[1] + 1)),
        "lights": [{"turn": round(float(rng.uniform(-LIGHT_TURN, LIGHT_TURN)), 1),
                    "tilt": round(float(rng.uniform(-LIGHT_TILT, LIGHT_TILT)), 1),
                    "scale": round(float(rng.uniform(*LIGHT_SCALE)), 3),
                    "shadow": bool(i == 0 or rng.random() < SHADOW_P)} for i in range(lights)],
        "headlight": round(float(rng.uniform(*HEADLIGHT_SCALE)), 3),
    }


def _contact(m: mujoco.MjModel, geoms: list[int], timeconst: float, solimp: list[float]) -> None:
    for g in geoms:
        m.geom_solref[g, 0] = timeconst
        m.geom_solimp[g, 0], m.geom_solimp[g, 1] = min(solimp), max(solimp)


def _rack_geoms(m: mujoco.MjModel, body: str) -> list[int]:
    """Tube / rack: the rack's geoms and every tube's (MuJoCo mixes the two geoms of a contact)."""
    return [g for g in range(m.ngeom) if m.geom_conaffinity[g]
            and any(n.startswith(("rack", "tube_")) or n == body for n in (m.geom(g).name, m.body(m.geom_bodyid[g]).name))]


def rigid(m: mujoco.MjModel, body: str) -> None:
    """The stiff tube / rack contacts of v11 on a scene without randomization (RACK_RIGID)."""
    _contact(m, _rack_geoms(m, body), RACK_RIGID[0], list(RACK_RIGID[1]))


def apply(m: mujoco.MjModel, rand: dict, body: str, arm: list[str]) -> None:
    """`body`: the target tube's body; `arm`: the joints whose damping is drawn."""
    hand = [g for g in range(m.ngeom) if "_hand_" in m.body(m.geom_bodyid[g]).name and m.geom_conaffinity[g]]
    _contact(m, hand, rand["hand_solref"], rand["hand_solimp"])
    _contact(m, _rack_geoms(m, body), rand["rack_solref"], rand["rack_solimp"])
    b = m.body(body).id
    m.body_mass[b] *= rand["tube_mass"]
    m.body_inertia[b] *= rand["tube_mass"]
    for j in arm:
        dof = m.joint(j).dofadr[0]
        m.dof_damping[dof] *= rand["damping"]
        m.dof_frictionloss[dof] *= rand["frictionloss"]
        m.dof_armature[dof] *= rand["armature"]
    for i, light in enumerate(rand["lights"][:m.nlight]):
        d = m.light_dir[i]
        azimuth = np.arctan2(d[1], d[0]) + np.radians(light["turn"])
        elevation = np.clip(np.arcsin(-d[2] / np.linalg.norm(d)) + np.radians(light["tilt"]), np.radians(30), np.radians(89))
        m.light_dir[i] = (np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), -np.sin(elevation))
        m.light_diffuse[i] *= light["scale"]
        m.light_castshadow[i] = light["shadow"]
    m.vis.headlight.ambient[:] = np.asarray(m.vis.headlight.ambient) * rand["headlight"]
    m.vis.headlight.diffuse[:] = np.asarray(m.vis.headlight.diffuse) * rand["headlight"]
    m.vis.map.shadowclip, m.vis.quality.shadowsize = SHADOW_CLIP, SHADOW_SIZE
    mujoco.mj_setConst(m, mujoco.MjData(m))  # the subtree masses, after the tube's
