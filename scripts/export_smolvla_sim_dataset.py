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


def infer_red_cube_position(image: np.ndarray, camera: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Estimate the tabletop red-cube world position from the source top frame."""
    mujoco.mj_forward(camera, data)
    rgb = image.astype(np.float32) / (255.0 if image.max() > 1.5 else 1.0)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (red > 0.45) & (red > green * 1.45) & (red > blue * 1.30) & (green < 0.40)
    y, x = np.where(mask & (np.indices(mask.shape)[0] > 100) & (np.indices(mask.shape)[0] < 420))
    if len(x) < 20:
        raise RuntimeError("could not locate a red cube in the source top frame")
    camera_id = camera.camera("top").id
    origin = data.cam_xpos[camera_id].copy()
    rotation = data.cam_xmat[camera_id].reshape(3, 3)
    focal = 480.0 / (2.0 * np.tan(np.deg2rad(camera.cam_fovy[camera_id]) / 2.0))
    ray_camera = np.array([(float(x.mean()) - 320.0) / focal, (240.0 - float(y.mean())) / focal, -1.0])
    ray_world = rotation @ ray_camera
    if not np.isfinite(ray_world).all() or ray_world[2] >= -1e-8 or origin[2] <= 0.015:
        raise ValueError("top camera ray does not intersect the cube-center plane in front of the camera")
    scale = (0.015 - origin[2]) / ray_world[2]
    return origin + scale * ray_world


def set_cube_start(model: mujoco.MjModel, data: mujoco.MjData, position: np.ndarray) -> None:
    # A free body's runtime position comes from qpos, not model.body_pos.
    address = model.jnt_qposadr[model.body("red_cube").jntadr[0]]
    data.qpos[address:address + 3] = position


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
    parser.add_argument("--episodes", nargs="*", type=int, help="episode indices; overrides --episode")
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()

    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"output root is not empty: {args.output_root}")

    source = LeRobotDataset(
        "lerobot/svla_so100_pickplace",
        root=args.dataset_root,
        revision=args.revision,
        download_videos=bool(args.episodes),
    )
    episode_indices = args.episodes if args.episodes else [args.episode]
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
    renderer = mujoco.Renderer(model, height=480, width=640)

    try:
        for episode in episode_indices:
            if episode < 0 or episode >= source.num_episodes:
                raise ValueError(f"episode {episode} is outside dataset range")
            row = source.meta.episodes[episode]
            start = int(row["dataset_from_index"])
            stop = int(row["dataset_to_index"])
            count = min(args.frames or (stop - start), stop - start)
            data = mujoco.MjData(model)
            if args.episodes:
                source_top = source[start]["observation.images.top"].permute(1, 2, 0).numpy()
                set_cube_start(model, data, infer_red_cube_position(source_top, model, data))
            initial_state = source[start]["observation.state"].numpy()
            initial_controls = to_controls(initial_state)
            for name, value in zip(JOINT_NAMES, initial_controls):
                data.qpos[model.jnt_qposadr[model.jnt(name).id]] = value
            data.ctrl[:] = initial_controls
            mujoco.mj_forward(model, data)
            for offset in range(count):
                index = start + offset
                output.add_frame(
                    {
                        "observation.state": state_values(data, model),
                        "action": source[index]["action"].numpy().astype(np.float32),
                        "observation.images.camera1": render_camera(renderer, data, "top"),
                        "observation.images.camera2": render_camera(renderer, data, "wrist_cam"),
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
            "episodes": episode_indices,
            "finalCubePositionM": cube.round(5).tolist(),
            "boxPositionM": box.round(5).tolist(),
        }
    )


if __name__ == "__main__":
    main()
