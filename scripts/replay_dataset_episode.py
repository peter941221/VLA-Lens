"""Replay recorded SO-100 actions in the assembled MuJoCo scene.

This separates scene/action-unit alignment from learned-policy quality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
LOW = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
HIGH = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])


def to_controls(action: np.ndarray) -> np.ndarray:
    result = np.deg2rad(action.astype(np.float64))
    result[5] = LOW[5] + action[5] / 100.0 * (HIGH[5] - LOW[5])
    return np.clip(result, LOW, HIGH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()

    dataset = LeRobotDataset("lerobot/svla_so100_pickplace", root=args.root, episodes=[args.episode], revision=args.revision, download_videos=False)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    first = dataset[0]["observation.state"].numpy()
    initial_controls = to_controls(first)
    for name, value in zip(JOINT_NAMES, initial_controls):
        data.qpos[model.jnt_qposadr[model.jnt(name).id]] = value
    data.ctrl[:] = initial_controls
    mujoco.mj_forward(model, data)
    cube_initial = data.body("red_cube").xpos.copy()
    min_distance = float(np.linalg.norm(data.body("Fixed_Jaw").xpos - cube_initial))
    max_height = float(cube_initial[2])
    count = min(args.frames, len(dataset))
    for index in range(count):
        target = to_controls(dataset[index]["action"].numpy())
        data.ctrl[:] = target
        for _ in range(round(500 / 30)):
            mujoco.mj_step(model, data)
        cube = data.body("red_cube").xpos
        min_distance = min(min_distance, float(np.linalg.norm(data.body("Fixed_Jaw").xpos - cube)))
        max_height = max(max_height, float(cube[2]))
    print(json.dumps({
        "episode": args.episode,
        "frames": count,
        "minJawDistanceM": min_distance,
        "cubeDisplacementM": float(np.linalg.norm(data.body("red_cube").xpos - cube_initial)),
        "maxCubeHeightM": max_height,
        "finalJointsDegrees": [float(np.rad2deg(data.qpos[model.jnt_qposadr[model.jnt(name).id]])) for name in JOINT_NAMES[:5]],
    }))


if __name__ == "__main__":
    main()
