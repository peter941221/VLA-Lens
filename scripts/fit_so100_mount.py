"""Fit a constant SO-100 base translation from recorded cube-contact states.

For each candidate observation, compute the gripper position from the exact
Menagerie model and its recorded SO-100 joint state. A sampled contact state
is expected to place a jaw near the static red cube. The median residual is a
robust mount translation estimate; unused episode frames validate it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
JAW_LOW = -0.174
JAW_HIGH = 1.75


def to_qpos(state: np.ndarray) -> np.ndarray:
    qpos = np.deg2rad(state.astype(np.float64))
    qpos[5] = JAW_LOW + (state[5] / 100.0) * (JAW_HIGH - JAW_LOW)
    return qpos


def gripper_positions(model: mujoco.MjModel, states: np.ndarray, root_yaw_degrees: float) -> np.ndarray:
    base_id = model.body("Base").id
    original_root_quat = model.body_quat[base_id * 4:base_id * 4 + 4].copy()
    original_root_pos = model.body_pos[base_id * 3:base_id * 3 + 3].copy()
    yaw = np.deg2rad(root_yaw_degrees) / 2
    model.body_quat[base_id * 4:base_id * 4 + 4] = [np.cos(yaw), 0, 0, np.sin(yaw)]
    model.body_pos[base_id * 3:base_id * 3 + 3] = 0
    data = mujoco.MjData(model)
    positions = []
    try:
        for state in states:
            qpos = to_qpos(state)
            for name, value in zip(JOINT_NAMES, qpos):
                data.qpos[model.jnt(name).qposadr[0]] = value
            mujoco.mj_forward(model, data)
            positions.append(data.body("Fixed_Jaw").xpos.copy())
    finally:
        model.body_quat[base_id * 4:base_id * 4 + 4] = original_root_quat
        model.body_pos[base_id * 3:base_id * 3 + 3] = original_root_pos
    return np.asarray(positions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--stop", type=int, default=180)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--root-yaw-degrees", type=float, default=90)
    parser.add_argument("--contact-radius", type=float, default=0.04)
    args = parser.parse_args()

    dataset = LeRobotDataset("lerobot/svla_so100_pickplace", root=args.root, episodes=[args.episode], revision=args.revision, download_videos=False)
    indices = np.arange(args.start, min(args.stop, len(dataset)), args.stride)
    states = np.stack([dataset[int(index)]["observation.state"].numpy() for index in indices])
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cube = data.body("red_cube").xpos.copy()
    positions = gripper_positions(model, states, args.root_yaw_degrees)
    residuals = cube - positions
    distances = np.linalg.norm(residuals, axis=1)
    contact_mask = distances <= args.contact_radius
    if contact_mask.sum() < 3:
        raise RuntimeError(f"Only {int(contact_mask.sum())} sampled states are within {args.contact_radius} m of the cube; no robust mount fit is possible")
    train_mask = (indices % 2) == 0
    fit_mask = contact_mask & train_mask
    validation_mask = contact_mask & ~train_mask
    offset = np.median(residuals[fit_mask], axis=0)
    validation_errors = np.linalg.norm(positions[validation_mask] + offset - cube, axis=1)
    print(json.dumps({
        "episode": args.episode,
        "rootYawDegrees": args.root_yaw_degrees,
        "sampledContactStates": int(contact_mask.sum()),
        "fitStates": int(fit_mask.sum()),
        "validationStates": int(validation_mask.sum()),
        "baseTranslationMeters": offset.round(5).tolist(),
        "validationMedianErrorMeters": float(np.median(validation_errors)) if len(validation_errors) else None,
        "validationP90ErrorMeters": float(np.percentile(validation_errors, 90)) if len(validation_errors) else None,
    }, indent=2))


if __name__ == "__main__":
    main()
