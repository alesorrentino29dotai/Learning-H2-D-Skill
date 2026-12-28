"""The openpi LeRobot dataset of a variant (h2d_openpi.py convert) as a GR00T-flavoured LeRobot v2
dataset (NVIDIA Isaac-GR00T, getting_started/data_preparation.md): the same episodes and frames,
so that GR00T and pi0.5 are trained on the same data.

- videos: one MP4 (H.264, yuv420p) per camera and episode, from the PNG frames in the parquet:
  observation.images.exterior (180x320), .wrist (180x320) and, for v9, .rack (224x224);
- observation.state: arm joints (7), gripper (1), touch (12): 20 values;
- action: arm joint targets (7) and gripper (1), absolute, as in openpi's dataset (GR00T makes the
  arm relative to the state itself: gr00t_h2d_config.py);
- annotation.human.task_description = task_index: the prompt, from meta/tasks.jsonl;
- meta/modality.json; GR00T computes meta/stats.json and relative_stats.json on its first run.

    python gr00t_convert.py /work/lerobot/h2d/rack_pinch_tac9 /work/gr00t_data/h2d_rack_tac9 [--episodes 3] [--jobs 8]

Runs in the openpi_server image (pyarrow, av, PIL); writes only under `out`.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CAMERAS = {"exterior": "exterior_image_1_left", "wrist": "wrist_image_left", "rack": "exterior_image_2_left"}
STATE = {"arm": (0, 7), "gripper": (7, 8), "tactile": (8, 20)}
ACTION = {"arm": (0, 7), "gripper": (7, 8)}


def video(frames: list[bytes], path: Path, fps: int) -> tuple[int, int]:
    import av
    import numpy as np
    from PIL import Image

    images = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in frames]
    h, w = images[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "18", "g": "15"}  # near-lossless, a key frame every second for random access
        for image in images:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return h, w


def episode(args: tuple[Path, Path, Path, list[str], int]) -> dict:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, out, rel, cameras, fps = args
    t = pq.read_table(src).to_pydict()
    n = len(t["frame_index"])
    shapes = {}
    for name in cameras:
        shapes[name] = video([f["bytes"] for f in t[CAMERAS[name]]],
                             out / "videos" / rel.parent.name / f"observation.images.{name}" / rel.name.replace(".parquet", ".mp4"), fps)
    state = np.concatenate([np.asarray(t["joint_position"], np.float32), np.asarray(t["gripper_position"], np.float32)[:, None],
                            np.asarray(t["tactile"], np.float32)], axis=1)
    action = np.asarray(t["actions"], np.float32)
    table = pa.table({
        "observation.state": pa.array(list(state), pa.list_(pa.float32(), state.shape[1])),
        "action": pa.array(list(action), pa.list_(pa.float32(), action.shape[1])),
        "timestamp": pa.array(np.asarray(t["timestamp"], np.float32)),
        "frame_index": pa.array(t["frame_index"], pa.int64()), "episode_index": pa.array(t["episode_index"], pa.int64()),
        "index": pa.array(t["index"], pa.int64()), "task_index": pa.array(t["task_index"], pa.int64()),
        "annotation.human.task_description": pa.array(t["task_index"], pa.int64()),
    })
    (out / "data" / rel.parent.name).mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out / "data" / rel)
    return {"frames": n, "shapes": shapes, "state": state.shape[1], "action": action.shape[1]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path, help="the openpi LeRobot dataset (meta/info.json, data/chunk-*)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, help="only the first n (a check)")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    info = json.loads((args.src / "meta" / "info.json").read_text())
    cameras = [name for name, key in CAMERAS.items() if key in info["features"]]
    files = sorted((args.src / "data").glob("chunk-*/episode_*.parquet"))[:args.episodes]
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "meta").mkdir(parents=True)
    todo = [(f, args.out, f.relative_to(args.src / "data"), cameras, info["fps"]) for f in files]
    with ProcessPoolExecutor(args.jobs) as pool:
        done = list(pool.map(episode, todo, chunksize=4))
    shapes, frames = done[0]["shapes"], sum(d["frames"] for d in done)
    episodes = (args.src / "meta" / "episodes.jsonl").read_text().splitlines()[:len(files)]  # in episode order, as files
    (args.out / "meta" / "episodes.jsonl").write_text("\n".join(episodes) + "\n")
    shutil.copy(args.src / "meta" / "tasks.jsonl", args.out / "meta" / "tasks.jsonl")
    vector = {"dtype": "float32"}
    features = {f"observation.images.{name}": {"dtype": "video", "shape": [*shapes[name], 3], "names": ["height", "width", "channel"],
                                               "info": {"video.fps": info["fps"], "video.codec": "h264", "video.pix_fmt": "yuv420p"}}
                for name in cameras}
    features |= {"observation.state": vector | {"shape": [done[0]["state"]]}, "action": vector | {"shape": [done[0]["action"]]},
                 "timestamp": {"dtype": "float32", "shape": [1]},
                 **{k: {"dtype": "int64", "shape": [1]} for k in ("frame_index", "episode_index", "index", "task_index",
                                                                  "annotation.human.task_description")}}
    chunks = sorted({f.parent.name for f in files})
    (args.out / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "robot_type": info.get("robot_type", "h2d_dex5"), "total_episodes": len(files),
        "total_frames": frames, "total_tasks": info["total_tasks"], "total_videos": len(files) * len(cameras),
        "total_chunks": len(chunks), "chunks_size": info["chunks_size"], "fps": info["fps"], "splits": {"train": f"0:{len(files)}"},
        "data_path": info["data_path"], "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features}, indent=2))
    modality = {"state": {k: {"start": a, "end": b} for k, (a, b) in STATE.items()},
                "action": {k: {"start": a, "end": b} for k, (a, b) in ACTION.items()},
                "video": {name: {"original_key": f"observation.images.{name}"} for name in cameras},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (args.out / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
    print("RESULT " + json.dumps({"episodes": len(files), "frames": frames, "cameras": cameras, "shapes": shapes}))


if __name__ == "__main__":
    main()
