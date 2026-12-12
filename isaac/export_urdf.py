"""Writes one URDF of the H2-D with Dex5-1 hands, for Isaac Sim's URDF importer.

    uv run python isaac/export_urdf.py isaac/build/h2d_dex5

The output folder gets `h2d_dex5.urdf` and a `meshes/` copy, so it can be moved as a unit.
Same robot as `build_model(hands="dex5")` in MuJoCo: Unitree's H2-D URDF without the Dex1
grippers, plus Unitree's Dex5-1 hands on the same assumed wrist mount, with:
- the distal joint of fingers 2-5 as a `mimic` of the middle one (assumed ratio, see sim/dex5.py);
- the right hand's torque limits of 0 replaced by the left hand's 0.93 Nm.
The base stays a fixed root link: Isaac adds the floating or planar base at load time.
"""

from __future__ import annotations

import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from h2d_skill.sim import dex5

ASSETS = Path(__file__).resolve().parents[1] / "src" / "h2d_skill" / "sim" / "assets"


def _rpy(quat_wxyz) -> str:
    """URDF roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll)) of a rotation, gimbal lock included."""
    import mujoco

    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat_wxyz, dtype=float))
    r = rot.reshape(3, 3)
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll, yaw = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    else:  # pitch at +-90 degrees: only roll -/+ yaw is defined, take roll = 0
        roll, yaw = 0.0, math.atan2(-r[0, 1], r[1, 1])
    return f"{roll:.9f} {pitch:.9f} {yaw:.9f}"


def _copy_meshes(root: ET.Element, source: Path, out: Path, prefix: str) -> None:
    for mesh in root.iter("mesh"):
        src = source / mesh.get("filename")
        name = f"{prefix}{src.name}"
        if not (out / "meshes" / name).exists():
            shutil.copy(src, out / "meshes" / name)
        mesh.set("filename", f"meshes/{name}")


def build(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "meshes").mkdir(exist_ok=True)
    body_urdf = ASSETS / "h2d" / "h2d.urdf"
    robot = ET.parse(body_urdf).getroot()
    robot.set("name", "h2d_dex5")
    for element in list(robot):
        if element.tag == "mujoco":
            robot.remove(element)
        name = element.get("name", "")
        if element.tag == "link" and "dex1" in name:
            robot.remove(element)
        if element.tag == "joint" and ("dex1" in element.find("child").get("link") or "dex1" in name
                                       or element.find("child").get("link").startswith(("left_base", "right_base"))):
            robot.remove(element)
    _copy_meshes(robot, body_urdf.parent, out, "")

    for side in dex5.SIDES:
        lay = dex5.layout(side)
        hand = ET.parse(dex5.URDF[side]).getroot()
        _copy_meshes(hand, dex5.URDF[side].parent, out, f"{side}_hand_")
        for link in hand.findall("link"):
            link.set("name", lay.prefix + link.get("name"))
            robot.append(link)
        followers = {f: (l, r) for f, l, r in lay.coupled}
        for joint in hand.findall("joint"):
            joint.set("name", lay.prefix + joint.get("name"))
            for tag in ("parent", "child"):
                joint.find(tag).set("link", lay.prefix + joint.find(tag).get("link"))
            limit = joint.find("limit")
            if limit is not None and float(limit.get("effort", 0)) == 0.0:
                limit.set("effort", str(dex5.TORQUE_LIMIT))
            if limit is not None and float(limit.get("velocity", 0)) == 0.0:
                limit.set("velocity", "0.76794")
            if joint.get("name") in followers:
                leader, ratio = followers[joint.get("name")]
                ET.SubElement(joint, "mimic", joint=leader, multiplier=f"{ratio:.6f}", offset="0")
            robot.append(joint)
        mount = ET.SubElement(robot, "joint", name=f"{side}_hand_mount_joint", type="fixed")
        ET.SubElement(mount, "origin", xyz=" ".join(f"{v:.6f}" for v in dex5.WRIST_OFFSET),
                      rpy=_rpy(dex5.mount_quat(side)))
        ET.SubElement(mount, "parent", link=f"{side}_wrist_yaw_link")
        ET.SubElement(mount, "child", link=lay.base)

    ET.indent(robot)
    path = out / "h2d_dex5.urdf"
    path.write_text('<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n")
    return path


def check(path: Path) -> None:
    """Loads the URDF back in MuJoCo and compares hand poses with build_model(hands='dex5')."""
    import mujoco

    from h2d_skill.sim import model as M

    exported = mujoco.MjModel.from_xml_path(str(path))
    reference = M.build_model("tabletop", hands="dex5")
    d1, d2 = mujoco.MjData(exported), mujoco.MjData(reference)
    mujoco.mj_forward(exported, d1)
    mujoco.mj_forward(reference, d2)
    worst = 0.0
    for side in dex5.SIDES:
        # The hand base is fused into the wrist on load (fixed joint): compare the fingers.
        for link in ("Link_11", "Link_34", "Link_54"):
            body = dex5.layout(side).prefix + link + side[0].upper()
            worst = max(worst, float(np.linalg.norm(d1.body(body).xpos - d2.body(body).xpos)))
            worst = max(worst, float(np.abs(d1.body(body).xmat - d2.body(body).xmat).max()) * 0.1)
    print(f"{path}: {exported.njnt} joints, {exported.nbody} bodies; hand poses match MuJoCo within {worst * 1000:.2f} mm")
    assert worst < 1e-4


if __name__ == "__main__":
    target = build(Path(sys.argv[1] if len(sys.argv) > 1 else "isaac/build/h2d_dex5"))
    check(target)
