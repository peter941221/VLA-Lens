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
    parser.add_argument("--actuator-kp", type=float, help="temporary position-servo gain override")
    parser.add_argument("--force-limit", type=float, help="temporary symmetric actuator force limit override")
    parser.add_argument("--base-z-offset", type=float, default=0.0, help="temporary world-Z offset for the robot base")
    parser.add_argument("--box-position", nargs=3, type=float, metavar=("X", "Y", "Z"), help="temporary world position for the target box")
    args = parser.parse_args()

    dataset = LeRobotDataset("lerobot/svla_so100_pickplace", root=args.root, episodes=[args.episode], revision=args.revision, download_videos=False)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    if args.base_z_offset:
        base_id = model.body("Base").id
        model.body_pos[base_id, 2] += args.base_z_offset
    if args.box_position is not None:
        model.body_pos[model.body("box").id] = args.box_position
    if args.actuator_kp is not None:
        for actuator_id in range(model.nu):
            model.actuator_gainprm[actuator_id, 0] = args.actuator_kp
            model.actuator_biasprm[actuator_id, 1] = -args.actuator_kp
    if args.force_limit is not None:
        model.actuator_forcerange[:] = [-args.force_limit, args.force_limit]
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
    max_joint_error_degrees = np.zeros(5, dtype=np.float64)
    jaw_contact_frames = 0
    fixed_jaw_contact_frames = 0
    moving_jaw_contact_frames = 0
    two_jaw_contact_frames = 0
    max_jaw_contact_force = 0.0
    minimum_contact_distance = float("inf")
    joint_errors = []
    diagnostics = {}
    sampled_frames = {100, 110, 120, 130, 140, 149, 160, 170, 180, 190, 200, 220, 250, 280, 299, 330, 360, 400, 430, 453}
    stable_placement_frames = 0
    max_stable_placement_frames = 0
    count = min(args.frames, len(dataset))
    for index in range(count):
        target = to_controls(dataset[index]["action"].numpy())
        data.ctrl[:] = target
        for _ in range(round(500 / 30)):
            mujoco.mj_step(model, data)
        actual_state = np.array([np.rad2deg(data.qpos[model.jnt_qposadr[model.jnt(name).id]]) for name in JOINT_NAMES[:5]])
        desired_state = dataset[index]["action"].numpy()[:5]
        max_joint_error_degrees = np.maximum(max_joint_error_degrees, np.abs(actual_state - desired_state))
        joint_errors.append(np.abs(actual_state - desired_state))
        cube_body_id = model.body("red_cube").id
        jaw_body_ids = {model.body("Fixed_Jaw").id, model.body("Moving_Jaw").id}
        has_jaw_contact = False
        contact_jaw_names = set()
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            body_a = int(model.geom_bodyid[contact.geom1])
            body_b = int(model.geom_bodyid[contact.geom2])
            if (body_a == cube_body_id and body_b in jaw_body_ids) or (body_b == cube_body_id and body_a in jaw_body_ids):
                has_jaw_contact = True
                jaw_body_id = body_b if body_a == cube_body_id else body_a
                contact_jaw_names.add(model.body(jaw_body_id).name)
                minimum_contact_distance = min(minimum_contact_distance, float(contact.dist))
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, contact_index, force)
                max_jaw_contact_force = max(max_jaw_contact_force, float(np.linalg.norm(force[:3])))
        jaw_contact_frames += int(has_jaw_contact)
        fixed_jaw_contact_frames += int("Fixed_Jaw" in contact_jaw_names)
        moving_jaw_contact_frames += int("Moving_Jaw" in contact_jaw_names)
        two_jaw_contact_frames += int(len(contact_jaw_names) == 2)
        if index in sampled_frames:
            diagnostics[str(index)] = {
                "desired": desired_state.round(2).tolist(),
                "actual": actual_state.round(2).tolist(),
                "jawPercent": float(dataset[index]["action"].numpy()[5]),
                "cubeDistance": float(np.linalg.norm(data.body("Fixed_Jaw").xpos - data.body("red_cube").xpos)),
                "cubePosition": data.body("red_cube").xpos.round(4).tolist(),
                "jawContact": has_jaw_contact,
                "contactJaws": sorted(contact_jaw_names),
            }
        cube = data.body("red_cube").xpos
        min_distance = min(min_distance, float(np.linalg.norm(data.body("Fixed_Jaw").xpos - cube)))
        max_height = max(max_height, float(cube[2]))
        box = data.body("box").xpos
        inside_box = abs(cube[0] - box[0]) <= 0.049 - 0.015 and abs(cube[1] - box[1]) <= 0.049 - 0.015
        above_box_floor = cube[2] - 0.015 >= 0.004 - 0.001
        released = all(np.linalg.norm(cube - data.body(name).xpos) >= 0.05 for name in ("Fixed_Jaw", "Moving_Jaw"))
        if inside_box and above_box_floor and released:
            stable_placement_frames += 1
            max_stable_placement_frames = max(max_stable_placement_frames, stable_placement_frames)
        else:
            stable_placement_frames = 0
    print(json.dumps({
        "episode": args.episode,
        "frames": count,
        "minJawDistanceM": min_distance,
        "jawContactFrames": jaw_contact_frames,
        "fixedJawContactFrames": fixed_jaw_contact_frames,
        "movingJawContactFrames": moving_jaw_contact_frames,
        "twoJawContactFrames": two_jaw_contact_frames,
        "maxJawContactForceN": max_jaw_contact_force,
        "minimumContactDistanceM": minimum_contact_distance if np.isfinite(minimum_contact_distance) else None,
        "maxJointTrackingErrorDegrees": max_joint_error_degrees.round(2).tolist(),
        "jointTrackingMaeDegrees": np.mean(np.asarray(joint_errors), axis=0).round(2).tolist() if joint_errors else None,
        "jointTrackingP90Degrees": np.percentile(np.asarray(joint_errors), 90, axis=0).round(2).tolist() if joint_errors else None,
        "contactWindowDiagnostics": diagnostics,
        "cubeDisplacementM": float(np.linalg.norm(data.body("red_cube").xpos - cube_initial)),
        "finalCubePositionM": data.body("red_cube").xpos.round(5).tolist(),
        "maxCubeHeightM": max_height,
        "placementCandidateAtEnd": bool(inside_box and above_box_floor and released),
        "maxStablePlacementFrames": max_stable_placement_frames,
        "maxStablePlacementSeconds": max_stable_placement_frames / 30.0,
        "finalJointsDegrees": [float(np.rad2deg(data.qpos[model.jnt_qposadr[model.jnt(name).id]])) for name in JOINT_NAMES[:5]],
    }))


if __name__ == "__main__":
    main()
