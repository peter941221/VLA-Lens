"""Export a recorded SO-100 episode as rendered simulation training data."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
LOW = np.array([-1.92, -3.32, -0.174, -1.66, -2.79, -0.174])
HIGH = np.array([1.92, 0.174, 3.14, 1.66, 2.79, 1.75])
TASK = "Pick up the cube and place it in the box."
PHYSICS_STEPS_PER_ACTION = round(500 / 30)


def to_controls(values: np.ndarray) -> np.ndarray:
    controls = np.deg2rad(values.astype(np.float64))
    controls[5] = LOW[5] + values[5] / 100.0 * (HIGH[5] - LOW[5])
    return np.clip(controls, LOW, HIGH)


def state_values(data: mujoco.MjData, model: mujoco.MjModel) -> np.ndarray:
    values = np.array(
        [
            np.rad2deg(data.qpos[model.jnt_qposadr[model.jnt(name).id]])
            for name in JOINT_NAMES[:5]
        ],
        dtype=np.float32,
    )
    jaw = data.qpos[model.jnt_qposadr[model.jnt("Jaw").id]]
    jaw_percent = (jaw - LOW[5]) / (HIGH[5] - LOW[5]) * 100.0
    return np.append(values, np.float32(jaw_percent))


def render_camera(
    renderer: mujoco.Renderer, data: mujoco.MjData, camera_name: str
) -> np.ndarray:
    renderer.update_scene(data, camera=camera_name)
    # Python Renderer already returns top-origin pixels on EGL/OSMesa.
    return renderer.render().copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path("public/assets/so100/assembled_scene.xml"),
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()

    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"output root is not empty: {args.output_root}")

    source = LeRobotDataset(
        "lerobot/svla_so100_pickplace",
        root=args.dataset_root,
        episodes=[args.episode],
        revision=args.revision,
        download_videos=False,
    )
    count = min(args.frames or len(source), len(source))
    source_features = source.features
    features = {
        "action": deepcopy(source_features["action"]),
        "observation.state": deepcopy(source_features["observation.state"]),
        "observation.images.camera1": deepcopy(
            source_features["observation.images.top"]
        ),
        "observation.images.camera2": deepcopy(
            source_features["observation.images.wrist"]
        ),
    }

    output = LeRobotDataset.create(
        repo_id="local/vla_lens_so100_sim_episode",
        fps=30,
        features=features,
        root=args.output_root,
        robot_type="so100",
        use_videos=True,
        video_backend="pyav",
        image_writer_threads=4,
    )
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    initial_state = source[0]["observation.state"].numpy()
    initial_controls = to_controls(initial_state)
    for name, value in zip(JOINT_NAMES, initial_controls):
        data.qpos[model.jnt_qposadr[model.jnt(name).id]] = value
    data.ctrl[:] = initial_controls
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)

    try:
        for index in range(count):
            output.add_frame(
                {
                    "observation.state": state_values(data, model),
                    "action": source[index]["action"].numpy().astype(np.float32),
                    "observation.images.camera1": render_camera(
                        renderer, data, "top"
                    ),
                    "observation.images.camera2": render_camera(
                        renderer, data, "wrist_cam"
                    ),
                    "task": TASK,
                }
            )
            data.ctrl[:] = to_controls(source[index]["action"].numpy())
            for _ in range(PHYSICS_STEPS_PER_ACTION):
                mujoco.mj_step(model, data)
        output.save_episode(parallel_encoding=True)
    finally:
        renderer.close()
        output.finalize()

    cube = data.body("red_cube").xpos
    box = data.body("box").xpos
    print(
        {
            "outputRoot": str(args.output_root),
            "episode": args.episode,
            "frames": count,
            "finalCubePositionM": cube.round(5).tolist(),
            "boxPositionM": box.round(5).tolist(),
        }
    )


if __name__ == "__main__":
    main()
