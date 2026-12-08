"""Run a rendered SO-100 pick-and-place rollout through the local bridge.

This diagnostic sends the current images and joints to SmolVLA and executes
action chunks on the same tick schedule as the browser.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
HOME_DEGREES = [0, -90, 90, 90, -90, 0]
BODY_NAMES = ["red_cube", "box", "Fixed_Jaw", "Moving_Jaw"]
CONTROL_HZ = 30
BOX_HALF_WIDTH = 0.049
CUBE_HALF_WIDTH = 0.015
BOX_FLOOR_TOP = 0.004
CONTACT_TOLERANCE = 0.001
RELEASE_DISTANCE = 0.05


def policy_to_controls(values: list[float] | np.ndarray) -> np.ndarray:
    controls = np.deg2rad(np.asarray(values, dtype=np.float64))
    controls[5] = -0.174 + (float(values[5]) / 100) * (1.75 + 0.174)
    return np.clip(controls, [-1.92, -3.32, -0.174, -1.66, -2.79, -0.174], [1.92, 0.174, 3.14, 1.66, 2.79, 1.75])


def image_url(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def body_position(data: mujoco.MjData, model: mujoco.MjModel, name: str) -> np.ndarray:
    return np.asarray(data.xpos[model.body(name).id], dtype=np.float64)


def is_placed(data: mujoco.MjData, model: mujoco.MjModel) -> bool:
    cube = body_position(data, model, "red_cube")
    box = body_position(data, model, "box")
    jaws = [body_position(data, model, name) for name in ("Fixed_Jaw", "Moving_Jaw")]
    released = all(np.linalg.norm(cube - jaw) >= RELEASE_DISTANCE for jaw in jaws)
    inside = abs(cube[0] - box[0]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH and abs(cube[1] - box[1]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    return bool(released and inside and cube[2] - CUBE_HALF_WIDTH >= BOX_FLOOR_TOP + box[2] - CONTACT_TOLERANCE)


def state_degrees(data: mujoco.MjData, model: mujoco.MjModel) -> list[float]:
    values = [float(np.rad2deg(data.qpos[model.jnt_qposadr[model.jnt(name).id]])) for name in JOINT_NAMES[:5]]
    jaw = float(data.qpos[model.jnt_qposadr[model.jnt("Jaw").id]])
    values.append(float((jaw + 0.174) / (1.75 + 0.174) * 100))
    return values


def call_bridge(endpoint: str, payload: dict[str, object]) -> tuple[np.ndarray, float]:
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    actions = np.asarray(result["actions"], dtype=np.float64)
    return actions, (time.perf_counter() - started) * 1000


def rollout(model: mujoco.MjModel, renderer: mujoco.Renderer, endpoint: str, seconds: float, episode: int, initial_state: list[float], fixed_latency_ticks: int | None = None, ticks_after_response: int = 1, cube_offset_mm: tuple[float, float] = (0, 0)) -> dict[str, object]:
    data = mujoco.MjData(model)
    cube_joint = model.body("red_cube").jntadr[0]
    cube_position_index = model.jnt_qposadr[cube_joint]
    cube_velocity_index = model.jnt_dofadr[cube_joint]
    data.qpos[cube_position_index:cube_position_index + 2] += np.asarray(cube_offset_mm) / 1000
    initial_controls = policy_to_controls(initial_state)
    for name, value in zip(JOINT_NAMES, initial_controls):
        joint_id = model.joint(name).id
        data.qpos[model.jnt_qposadr[joint_id]] = value
    data.ctrl[:] = initial_controls
    mujoco.mj_forward(model, data)
    initial_cube = body_position(data, model, "red_cube").copy()
    max_cube_height = float(initial_cube[2])
    max_cube_displacement = 0.0
    min_gripper_distance = min(float(np.linalg.norm(initial_cube - body_position(data, model, name))) for name in ("Fixed_Jaw", "Moving_Jaw"))
    first_state = state_degrees(data, model)
    first_action: list[float] | None = None
    stable_ticks = 0
    longest_stable_ticks = 0
    lifted_with_both_jaws_ticks = 0
    cube_body = model.body("red_cube").id
    jaw_bodies = {model.body("Fixed_Jaw").id, model.body("Moving_Jaw").id}
    latencies: list[float] = []
    applied_actions = 0
    max_sim_ticks = max(1, int(seconds * CONTROL_HZ))
    sim_ticks = 0
    physics_steps = 0
    decision_count = 0
    active_chunk = None
    active_start = 0

    def advance_tick() -> None:
        nonlocal sim_ticks, physics_steps, stable_ticks, max_cube_height
        nonlocal max_cube_displacement, min_gripper_distance, applied_actions, first_action
        nonlocal longest_stable_ticks, lifted_with_both_jaws_ticks
        sim_ticks += 1
        target_step = int(np.ceil(sim_ticks / (model.opt.timestep * CONTROL_HZ) - 1e-10))
        # The worker applies the next action just before crossing its tick boundary.
        while physics_steps < target_step - 1:
            mujoco.mj_step(model, data)
            physics_steps += 1
        index = sim_ticks - active_start
        if active_chunk is not None and 0 <= index < len(active_chunk):
            action = active_chunk[index]
            if first_action is None:
                first_action = action.tolist()
            data.ctrl[:] = np.clip(policy_to_controls(action), model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            applied_actions += 1
        mujoco.mj_step(model, data)
        physics_steps += 1
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        cube_position = body_position(data, model, "red_cube")
        max_cube_height = max(max_cube_height, float(cube_position[2]))
        settled = np.linalg.norm(data.qvel[cube_velocity_index:cube_velocity_index + 3]) < 0.02
        inside_height = cube_position[2] <= body_position(data, model, "box")[2] + 0.035
        lifted = max_cube_height - initial_cube[2] >= 0.045
        stable_ticks = stable_ticks + 1 if lifted and settled and inside_height and is_placed(data, model) else 0
        longest_stable_ticks = max(longest_stable_ticks, stable_ticks)
        if cube_position[2] - initial_cube[2] >= 0.045:
            touching = set()
            for contact in data.contact:
                bodies = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
                if cube_body in bodies:
                    touching.update(bodies & jaw_bodies)
            lifted_with_both_jaws_ticks += int(touching == jaw_bodies)
        max_cube_displacement = max(max_cube_displacement, float(np.linalg.norm(cube_position - initial_cube)))
        min_gripper_distance = min(min_gripper_distance, *(float(np.linalg.norm(cube_position - body_position(data, model, name))) for name in ("Fixed_Jaw", "Moving_Jaw")))

    while sim_ticks < max_sim_ticks:
        renderer.update_scene(data, camera="top")
        # mujoco.Renderer.render() already flips EGL/OSMesa readback to the
        # top-origin image returned by the Python API. Do not flip it again:
        # the browser WebGL path has a separate explicit row inversion.
        front = renderer.render().copy()
        renderer.update_scene(data, camera="wrist_cam")
        wrist = renderer.render().copy()
        first_tick = sim_ticks + 1
        action_chunk, latency = call_bridge(endpoint, {
            "state": state_degrees(data, model),
            "front": image_url(front),
            "wrist": image_url(wrist),
            "task": "Pick up the cube and place it in the box.",
            "applyTick": first_tick,
        })
        if action_chunk.ndim != 2 or action_chunk.shape[1] != 6 or len(action_chunk) == 0 or not np.isfinite(action_chunk).all():
            raise RuntimeError(f"bridge returned invalid action chunk shape/value: {action_chunk.shape}")
        latency_ticks = max(0, int(np.floor(latency * CONTROL_HZ / 1000)))
        if fixed_latency_ticks is not None:
            latency_ticks = fixed_latency_ticks
        decision_count += 1
        latencies.append(latency)
        for _ in range(min(latency_ticks, max_sim_ticks - sim_ticks)):
            advance_tick()
            if stable_ticks >= CONTROL_HZ:
                break
        if stable_ticks >= CONTROL_HZ or sim_ticks >= max_sim_ticks:
            break
        active_chunk, active_start = action_chunk, first_tick
        for _ in range(min(ticks_after_response, max_sim_ticks - sim_ticks)):
            advance_tick()
            if stable_ticks >= CONTROL_HZ:
                break
        if stable_ticks >= CONTROL_HZ:
            break
    return {
        "episode": episode,
        "cubeOffsetMm": cube_offset_mm,
        "success": stable_ticks >= CONTROL_HZ,
        "ticks": sim_ticks,
        "decisions": decision_count,
        "stableSeconds": longest_stable_ticks / CONTROL_HZ,
        "liftedWithBothJawsTicks": lifted_with_both_jaws_ticks,
        "latencyMeanMs": float(np.mean(latencies)),
        "latencyP90Ms": float(np.percentile(latencies, 90)),
        "appliedActions": applied_actions,
        "maxCubeHeight": max_cube_height,
        "maxCubeDisplacement": max_cube_displacement,
        "minGripperDistance": min_gripper_distance,
        "finalCubePositionM": body_position(data, model, "red_cube").tolist(),
        "boxPositionM": body_position(data, model, "box").tolist(),
        "firstState": first_state,
        "firstAction": first_action,
        "finalState": state_degrees(data, model),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8765/predict")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--fixed-latency-ticks", type=int, help="override measured inference delay for controlled comparisons")
    parser.add_argument("--ticks-after-response", type=int, default=1)
    parser.add_argument("--cube-offset-mm", nargs=2, type=float, action="append", metavar=("X", "Y"))
    parser.add_argument("--initial-state", nargs=6, type=float, default=HOME_DEGREES, metavar=("ROT", "PITCH", "ELBOW", "WRIST_PITCH", "WRIST_ROLL", "JAW"))
    args = parser.parse_args()
    if args.ticks_after_response < 1 or (args.fixed_latency_ticks is not None and args.fixed_latency_ticks < 0):
        parser.error("tick delays must be nonnegative and at least one tick must run after a response")
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    renderer = mujoco.Renderer(model, height=480, width=640)
    results = []
    try:
        for offset in args.cube_offset_mm or [(0, 0)]:
            for _ in range(args.episodes):
                result = rollout(model, renderer, args.endpoint, args.seconds, len(results), args.initial_state, args.fixed_latency_ticks, args.ticks_after_response, tuple(offset))
                results.append(result)
                print(json.dumps(result), flush=True)
    finally:
        renderer.close()
    print(json.dumps({"episodes": len(results), "successes": sum(bool(item["success"]) for item in results), "successRate": sum(bool(item["success"]) for item in results) / len(results)}), flush=True)


if __name__ == "__main__":
    main()
