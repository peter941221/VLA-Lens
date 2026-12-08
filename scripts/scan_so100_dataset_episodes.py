"""Measure which recorded dataset episodes replay as successful in the fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from export_smolvla_sim_dataset import infer_red_cube_position, set_cube_start, to_controls

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
PHYSICS_STEPS_PER_ACTION = round(500 / 30)
BOX_HALF_WIDTH = 0.049
CUBE_HALF_WIDTH = 0.015
RELEASE_DISTANCE = 0.05


def placed(data: mujoco.MjData, model: mujoco.MjModel) -> bool:
    cube = data.body("red_cube").xpos
    box = data.body("box").xpos
    released = all(
        np.linalg.norm(cube - data.body(name).xpos) >= RELEASE_DISTANCE
        for name in ("Fixed_Jaw", "Moving_Jaw")
    )
    inside = abs(cube[0] - box[0]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH and abs(cube[1] - box[1]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    above_floor = cube[2] - CUBE_HALF_WIDTH >= 0.004 - 0.001
    return bool(released and inside and above_floor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--episodes", nargs="*", type=int)
    args = parser.parse_args()

    dataset = LeRobotDataset("lerobot/svla_so100_pickplace", root=args.root, revision=args.revision, download_videos=True)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    episodes = args.episodes if args.episodes else list(range(dataset.num_episodes))
    results = []

    for episode in episodes:
        if episode < 0 or episode >= dataset.num_episodes:
            raise ValueError(f"episode {episode} is outside dataset range")
        metadata = dataset.meta.episodes[episode]
        start = int(metadata["dataset_from_index"])
        stop = int(metadata["dataset_to_index"])
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        first = dataset[start]
        cube_position = infer_red_cube_position(first["observation.images.top"].permute(1, 2, 0).numpy(), model, data)
        set_cube_start(model, data, cube_position)
        initial_controls = to_controls(first["observation.state"].numpy())
        data.ctrl[:] = initial_controls
        for name, value in zip(JOINT_NAMES, initial_controls):
            data.qpos[model.jnt_qposadr[model.jnt(name).id]] = value
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.body("red_cube").xpos, cube_position, atol=1e-9)
        initial_z = float(data.body("red_cube").xpos[2])
        max_z = initial_z
        two_jaw_frames = 0
        stable_frames = 0
        max_stable_frames = 0
        for index in range(start, stop):
            data.ctrl[:] = to_controls(dataset[index]["action"].numpy())
            for _ in range(PHYSICS_STEPS_PER_ACTION):
                mujoco.mj_step(model, data)
            cube_body = model.body("red_cube").id
            jaw_body_ids = {model.body("Fixed_Jaw").id, model.body("Moving_Jaw").id}
            touching = set()
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                body_a = int(model.geom_bodyid[contact.geom1])
                body_b = int(model.geom_bodyid[contact.geom2])
                if (body_a == cube_body and body_b in jaw_body_ids) or (body_b == cube_body and body_a in jaw_body_ids):
                    jaw_id = body_b if body_a == cube_body else body_a
                    touching.add(jaw_id)
            two_jaw_frames += int(len(touching) == 2)
            cube_z = float(data.body("red_cube").xpos[2])
            max_z = max(max_z, cube_z)
            if placed(data, model):
                stable_frames += 1
                max_stable_frames = max(max_stable_frames, stable_frames)
            else:
                stable_frames = 0
        final_cube = data.body("red_cube").xpos.copy()
        result = {
            "episode": episode,
            "frames": stop - start,
            "cubeStartXY": cube_position[:2].round(4).tolist(),
            "cubeFinalXYZ": final_cube.round(4).tolist(),
            "cubeMaxZ": round(max_z, 4),
            "liftM": round(max_z - initial_z, 4),
            "twoJawFrames": two_jaw_frames,
            "placementSeconds": round(max_stable_frames / 30, 2),
            "success": max_stable_frames >= 30,
        }
        results.append(result)
        print(json.dumps(result), flush=True)

    print(json.dumps({"episodes": len(results), "successes": sum(item["success"] for item in results)}), flush=True)


if __name__ == "__main__":
    main()
