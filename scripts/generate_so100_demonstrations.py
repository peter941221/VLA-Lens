"""Retarget the successful SO-100 demonstration to shifted cube starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq

from evaluate_smolvla_closed_loop import HOME_DEGREES
from export_smolvla_sim_dataset import (
    HIGH, JOINT_NAMES, LOW, TASK, render_camera, set_cube_start, state_values, to_controls,
)


FPS = 30
MISSED_APPROACH_FRAMES = 170
TRIM_STABLE_SECONDS = 1.5


def retarget(model, actions, offset):
    """Translate the grasp segment and blend back to the original release pose."""
    data = mj.MjData(model)
    joints = [model.jnt(name).id for name in JOINT_NAMES]
    qpos = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints[:5]]
    wrist = model.body("Fixed_Jaw").id
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    result = actions.copy()
    delta = np.r_[offset, 0.0]
    for frame, action in enumerate(actions):
        blend = np.interp(frame, [50, 105, 195, 245], [0, 1, 1, 0])
        if blend == 0:
            continue
        data.qpos[qpos] = action
        mj.mj_fwdPosition(model, data)
        desired = data.xpos[wrist].copy() + blend * delta
        rotation = data.xmat[wrist].reshape(3, 3).copy()
        for _ in range(8):
            current = data.xmat[wrist].reshape(3, 3)
            angular = 0.5 * np.cross(current.T, rotation.T).sum(axis=0)
            error = np.r_[desired - data.xpos[wrist], 0.07 * angular]
            mj.mj_jacBody(model, data, jacp, jacr, wrist)
            jac = np.vstack((jacp[:, dofs], 0.07 * jacr[:, dofs]))
            step = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(5), jac.T @ error)
            data.qpos[qpos[:5]] = np.clip(data.qpos[qpos[:5]] + np.clip(step, -0.07, 0.07), LOW[:5], HIGH[:5])
            mj.mj_fwdPosition(model, data)
        result[frame] = data.qpos[qpos]
    return result


def rollout(model, initial, actions, offset, record=None, record_from=0, browser_timing=False, trim_after_placement=False):
    data = mj.MjData(model)
    cube = model.body("red_cube").id
    box = model.body("box").id
    jaws = [model.body(name).id for name in ("Fixed_Jaw", "Moving_Jaw")]
    qpos = [model.jnt(name).qposadr[0] for name in JOINT_NAMES]
    cube_dof = model.jnt_dofadr[model.body("red_cube").jntadr[0]]
    set_cube_start(model, data, model.body_pos[cube] + np.r_[offset, 0.0])
    data.qpos[qpos] = initial
    data.ctrl[:] = initial
    mj.mj_forward(model, data)
    stable = run = 0
    height = 0.0
    previous_step = 0
    for frame, action in enumerate(actions, 1):
        if record and frame > record_from:
            record(data, action)
        next_step = int(np.ceil(frame / (model.opt.timestep * FPS) - 1e-10))
        substeps = next_step - previous_step
        if browser_timing and substeps > 1:
            # The worker holds the prior command until the step that crosses
            # the next control tick, then applies the new command.
            mj.mj_step(model, data, nstep=substeps - 1)
            substeps = 1
        data.ctrl[:] = action
        mj.mj_step(model, data, nstep=substeps)
        previous_step = next_step
        mj.mj_kinematics(model, data)
        mj.mj_camlight(model, data)
        position = data.xpos[cube]
        height = max(height, float(position[2]))
        released = min(np.linalg.norm(data.xpos[jaw] - position) for jaw in jaws) >= 0.05
        inside = np.max(np.abs(position[:2] - data.xpos[box, :2])) <= 0.03
        settled = np.linalg.norm(data.qvel[cube_dof:cube_dof + 3]) < 0.02
        run = run + 1 if released and inside and settled and 0.018 <= position[2] <= 0.035 else 0
        stable = max(run, stable)
        if trim_after_placement and height > 0.06 and run >= FPS * TRIM_STABLE_SECONDS:
            break
    return {"success": bool(stable >= FPS and height > 0.06), "stableSeconds": stable / FPS, "maxHeightM": height}


def approach_from_home(home, initial):
    progress = np.linspace(0, 1, 46)[1:, None]
    eased = progress**2 * (3 - 2 * progress)
    return np.vstack((home + eased * (initial - home), np.repeat(initial[None, :], 15, axis=0)))


def plan_recovery(model, initial, actions, planned, offset, prefix, browser_timing=False):
    open_jaw = to_controls(np.array([0, 0, 0, 0, 0, 35]))[5]
    for miss_mm in [(0, 25), (-25, 0), (0, -25), (30, 30)]:
        missed = retarget(model, actions, offset + np.asarray(miss_mm) / 1000)[:MISSED_APPROACH_FRAMES]
        attempt = np.vstack((prefix, missed))
        miss_result = rollout(model, initial, attempt, offset, browser_timing=browser_timing)
        if miss_result["maxHeightM"] >= 0.02:
            continue
        retreat = missed[::-1].copy()
        retreat[:, 5] = np.maximum(retreat[:, 5], open_jaw)
        reopen = np.repeat(retreat[:1], 12, axis=0)
        retry = np.vstack((attempt, reopen, retreat, planned))
        result = rollout(model, initial, retry, offset, browser_timing=browser_timing)
        if result["success"]:
            return retry, len(attempt), {
                **result, "missTargetOffsetMm": miss_mm, "missMaxHeightM": miss_result["maxHeightM"],
            }
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="episode 0 LeRobot Parquet shard")
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--offset-mm", nargs=2, type=float, action="append", required=True, metavar=("X", "Y"))
    parser.add_argument("--output-root", type=Path, help="write only successful trajectories to a new LeRobot dataset")
    parser.add_argument("--from-home", action="store_true", help="begin at the browser's reset pose")
    parser.add_argument("--include-recovery", action="store_true", help="also export successful corrections starting after a missed grasp")
    parser.add_argument("--browser-timing", action="store_true", help="apply new controls on the same boundary step as the browser worker")
    parser.add_argument("--trim-after-placement", action="store_true", help="end recordings after 1.5 seconds of settled placement")
    args = parser.parse_args()
    if args.output_root and args.output_root.exists():
        parser.error("--output-root must be a new directory")
    rows = pq.ParquetFile(args.source).read(columns=["observation.state", "action", "episode_index"]).to_pydict()
    indices = [index for index, episode in enumerate(rows["episode_index"]) if episode == 0]
    if not indices:
        parser.error("source shard does not contain episode 0")
    source_initial = to_controls(np.asarray(rows["observation.state"][indices[0]]))
    actions = np.stack([to_controls(np.asarray(rows["action"][i])) for i in indices])
    model = mj.MjModel.from_xml_path(str(args.scene))
    initial = to_controls(np.asarray(HOME_DEGREES)) if args.from_home else source_initial
    settle = np.repeat(source_initial[None, :], 15, axis=0)
    prefix = approach_from_home(initial, source_initial) if args.from_home else actions[:0]

    candidates = []
    direct_successes = recovery_successes = 0
    for offset_mm in args.offset_mm:
        offset = np.asarray(offset_mm) / 1000
        planned = retarget(model, actions, offset)
        result = rollout(model, initial, np.vstack((prefix, planned)), offset, browser_timing=args.browser_timing)
        if not result["success"]:
            # Joint-target translation does not account for the compliant
            # contact dynamics. Validate nearby grasp targets in simulation.
            corrections = [(0, y) for y in (-2, 2, -4, 4)]
            corrections += [(x, y) for x in (-2, 2, -4, 4) for y in (0, -2, 2, -4, 4)]
            for correction in corrections:
                candidate = retarget(model, actions, offset + np.asarray(correction) / 1000)
                trial = rollout(model, initial, np.vstack((prefix, candidate)), offset, browser_timing=args.browser_timing)
                if trial["success"]:
                    planned, result = candidate, {**trial, "targetCorrectionMm": correction}
                    break
        print(json.dumps({"offsetMm": offset_mm, **result}), flush=True)
        if result["success"]:
            direct_successes += 1
            candidates.append((offset, np.vstack((prefix, planned)), 0))
            if args.include_recovery:
                recovery = plan_recovery(model, initial, actions, np.vstack((settle, planned)), offset, prefix, args.browser_timing)
                if recovery is not None:
                    retry, record_from, result = recovery
                    recovery_successes += 1
                    candidates.append((offset, retry, record_from))
                else:
                    result = {"success": False}
                print(json.dumps({"offsetMm": offset_mm, "recovery": result}), flush=True)

    print(json.dumps({"successes": direct_successes, "recoverySuccesses": recovery_successes,
                      "attempts": len(args.offset_mm)}), flush=True)
    if args.output_root and candidates:
        export(model, initial, candidates, args.output_root, args.browser_timing, args.trim_after_placement)


def export(model, initial, candidates, root, browser_timing, trim_after_placement):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joint_labels = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex",
                    "main_wrist_flex", "main_wrist_roll", "main_gripper"]
    joints = {"dtype": "float32", "shape": (6,), "names": joint_labels}
    video = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    features = {"observation.state": joints, "action": joints,
                "observation.images.camera1": video, "observation.images.camera2": video}
    output = LeRobotDataset.create(repo_id="local/vla_lens_so100_retarget", fps=FPS, features=features,
                                   root=root, robot_type="so100", video_backend="pyav",
                                   image_writer_threads=4)
    try:
        with mj.Renderer(model, height=480, width=640) as renderer:
            def record(data, action):
                labels = np.rad2deg(action).astype(np.float32)
                labels[5] = 100 * (action[5] - LOW[5]) / (HIGH[5] - LOW[5])
                output.add_frame({
                    "observation.state": state_values(data, model), "action": labels, "task": TASK,
                    "observation.images.camera1": render_camera(renderer, data, "top"),
                    "observation.images.camera2": render_camera(renderer, data, "wrist_cam"),
                })

            for offset, planned, record_from in candidates:
                result = rollout(model, initial, planned, offset, record, record_from, browser_timing, trim_after_placement)
                if not result["success"]:
                    raise RuntimeError(f"Recorded rollout diverged at {offset.tolist()}")
                output.save_episode(parallel_encoding=True)
    finally:
        output.finalize()


if __name__ == "__main__":
    main()
