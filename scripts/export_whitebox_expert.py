"""Record and measure the exact expert rollout used by white-box inspection.

The first recorded observation is the initial state. Action n takes effect on
the physics step crossing tick n+1, matching physics.worker.ts. The report is
written even when the expert fails, but a failing run is not an accepted demo.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from evaluate_smolvla_closed_loop import BODY_NAMES, JOINT_NAMES, is_placed, policy_to_controls

REVISION = "728583b5eaf9e739a7f119e2def466fa1d552402"
SOURCE_SHA256 = "e74b2786f24bc5bb8d9e6b82f5f16cc4ae921fcaf42cabdcb9bf939ca78767e1"
CONTROL_HZ = 30
ROBOT_BODIES = {"Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"}


def rollout_target_poses(model: mujoco.MjModel, obs: dict, actions: list[list[float]] | np.ndarray) -> list[dict]:
    """Roll out 16 30-Hz control steps in MuJoCo from `obs` so forks branch smoothly from the live arm pose."""
    data = mujoco.MjData(model)
    data.qpos[:] = obs["qpos"]
    data.ctrl[:] = [obs["qpos"][model.jnt(name).qposadr[0]] for name in JOINT_NAMES]
    mujoco.mj_forward(model, data)
    results = []
    step = 0
    for tick in range(1, 17):
        boundary = math.ceil(tick / (CONTROL_HZ * model.opt.timestep) - 1e-10)
        while step < boundary - 1:
            mujoco.mj_step(model, data)
            step += 1
        data.ctrl[:] = np.clip(
            policy_to_controls(actions[tick - 1]),
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        mujoco.mj_step(model, data)
        step += 1
        index = tick - 1
        if index in (0, 7, 15):
            poses = []
            for geom in obs["geomPoses"]:
                if geom["bodyName"] not in ROBOT_BODIES:
                    continue
                quaternion = np.empty(4)
                mujoco.mju_mat2Quat(quaternion, data.geom_xmat[geom["id"]])
                poses.append({
                    "id": geom["id"],
                    "position": data.geom_xpos[geom["id"]].tolist(),
                    "quaternion": quaternion.tolist(),
                })
            results.append({"actionIndex": index, "robotGeomTransforms": poses})
    return results


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def scene_assets(scene: Path) -> dict[str, str]:
    root = ET.parse(scene).getroot()
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    files = {scene.resolve()}
    for node in root.findall("./asset/*"):
        filename = node.get("file")
        if filename:
            subdir = meshdir if node.tag == "mesh" else texturedir if node.tag == "texture" else ""
            files.add((scene.parent / subdir / filename).resolve())
    return {str(path.relative_to(scene.parent.resolve())): digest(path.read_bytes()) for path in sorted(files)}


def snapshot(model: mujoco.MjModel, data: mujoco.MjData, step: int) -> dict:
    mujoco.mj_forward(model, data)
    cameras = {}
    for name, camera in (("front", "top"), ("wrist", "wrist_cam")):
        index = model.camera(camera).id
        cameras[name] = {"position": data.cam_xpos[index].tolist(), "rotation": data.cam_xmat[index].tolist(),
                         "fovy": float(model.cam_fovy[index]), "width": 640, "height": 480}
    geometries = []
    for index in range(model.ngeom):
        if model.geom_group[index] >= 3:
            continue
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, data.geom_xmat[index])
        material = model.geom_matid[index]
        geometries.append({"id": index, "type": int(model.geom_type[index]), "meshId": int(model.geom_dataid[index]),
                           "bodyName": model.body(model.geom_bodyid[index]).name or "",
                           "position": data.geom_xpos[index].tolist(), "quaternion": quaternion.tolist(),
                           "size": model.geom_size[index].tolist(),
                           "rgba": (model.mat_rgba[material] if material >= 0 else model.geom_rgba[index]).tolist()})
    return {"type": "snapshot", "sessionId": 1, "obsId": f"1-{step}", "physicsStep": step,
            "simTime": float(data.time), "qpos": data.qpos.tolist(),
            "bodies": {name: {"position": data.body(name).xpos.tolist(), "quaternion": data.body(name).xquat.tolist()} for name in BODY_NAMES},
            "cameras": cameras, "geomPoses": geometries,
            "joints": {name: float(data.qpos[model.jnt(name).qposadr[0]]) for name in JOINT_NAMES}}


def contacts(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    cube = model.body("red_cube").id
    jaw_ids = {model.body(name).id: name for name in ("Fixed_Jaw", "Moving_Jaw")}
    found = set()
    for contact in data.contact:
        bodies = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
        if cube in bodies:
            found.update(jaw_ids[body] for body in bodies if body in jaw_ids)
    return sorted(found)


def generate_clean_ik_trajectory(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth, collision-safe minimum-jerk pick-and-place trajectory."""
    data = mujoco.MjData(model)
    joint_ids = [model.jnt(name).id for name in JOINT_NAMES]
    qpos_adr = model.jnt_qposadr[joint_ids]
    dof_adr = model.jnt_dofadr[joint_ids[:5]]
    wrist = model.body("Fixed_Jaw").id
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    pinch_local = np.array([-0.0094, -0.0914, 0.0], dtype=np.float64)

    def min_jerk(s: float) -> float:
        s = float(np.clip(s, 0.0, 1.0))
        return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5

    def solve_ik(q_init: np.ndarray, target_pinch: np.ndarray, jaw_rad: float) -> np.ndarray:
        data.qpos[qpos_adr[:5]] = q_init
        data.qpos[qpos_adr[5]] = jaw_rad
        mujoco.mj_fwdPosition(model, data)
        for _ in range(60):
            rot = data.body("Fixed_Jaw").xmat.reshape(3, 3)
            pinch = data.body("Fixed_Jaw").xpos + rot @ pinch_local
            pos_err = target_pinch - pinch
            axis_err = np.cross(rot[:, 1], np.array([0.0, 0.0, 1.0]))
            mujoco.mj_jac(model, data, jacp, jacr, pinch, wrist)
            jac = np.vstack((jacp[:, dof_adr], 0.025 * jacr[:, dof_adr]))
            err = np.r_[pos_err, 0.025 * axis_err]
            dq = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(5), jac.T @ err)
            data.qpos[qpos_adr[:5]] = np.clip(
                data.qpos[qpos_adr[:5]] + np.clip(dq, -0.08, 0.08),
                model.jnt_range[joint_ids[:5], 0],
                model.jnt_range[joint_ids[:5], 1],
            )
            mujoco.mj_fwdPosition(model, data)
        return data.qpos[qpos_adr[:5]].copy()

    home_rad = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.0], dtype=np.float64)
    initial_policy = np.array([0.0, -1.57 * 180.0 / math.pi, 1.57 * 180.0 / math.pi, 1.57 * 180.0 / math.pi, -1.57 * 180.0 / math.pi, (0.0 + 0.174) / (1.75 + 0.174) * 100.0], dtype=np.float64)
    data.qpos[qpos_adr] = home_rad
    mujoco.mj_fwdPosition(model, data)
    p0 = data.body("Fixed_Jaw").xpos + data.body("Fixed_Jaw").xmat.reshape(3, 3) @ pinch_local
    cube_xy = model.body("red_cube").pos[:2]
    box_xy = model.body("box").pos[:2]
    p1 = np.array([cube_xy[0], cube_xy[1], 0.085])
    p2 = np.array([cube_xy[0], cube_xy[1], 0.020])
    p3 = np.array([cube_xy[0], cube_xy[1], 0.115])
    p4 = np.array([box_xy[0], box_xy[1], 0.115])
    p5 = np.array([box_xy[0], box_xy[1], 0.050])
    p6 = np.array([box_xy[0], box_xy[1], 0.120])
    grip_pct = 19.0
    segments = [
        (15, p0, p0, float(initial_policy[5]), 42.0),
        (45, p0, p1, 42.0, 42.0),
        (30, p1, p2, 42.0, 42.0),
        (25, p2, p2, 42.0, grip_pct),
        (35, p2, p3, grip_pct, grip_pct),
        (55, p3, p4, grip_pct, grip_pct),
        (30, p4, p5, grip_pct, grip_pct),
        (20, p5, p5, grip_pct, 45.0),
        (25, p5, p6, 45.0, 45.0),
        (45, p6, p6, 45.0, 45.0),
    ]
    q_cur = home_rad[:5].copy()
    planned = []
    for n_frames, pa, pb, ja, jb in segments:
        for k in range(1, n_frames + 1):
            s = min_jerk(k / n_frames)
            pt = pa + s * (pb - pa)
            jpct = ja + s * (jb - ja)
            jaw_rad = -0.174 + (jpct / 100.0) * (1.75 + 0.174)
            q_cur = solve_ik(q_cur, pt, jaw_rad)
            planned.append(list(np.rad2deg(q_cur)) + [jpct])
    return initial_policy, np.asarray(planned, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="pinned source Parquet shard")
    parser.add_argument("--trajectory", choices=("clean-ik", "source"), default="clean-ik", help="clean-ik plans a penetration-free trajectory in the workspace scene")
    parser.add_argument("--scene", type=Path, default=Path("public/assets/so100/assembled_scene.xml"))
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--phase", choices=("browser", "interval-start"), default="browser", help="interval-start is a diagnostic comparison only")
    parser.add_argument("--images", action="store_true", help="embed the two camera images for diagnostic observations")
    parser.add_argument("--extra-sample-stride", type=int, default=0, help="also embed images on every N-th observation for continuous inspection")
    parser.add_argument("--max-penetration-mm", type=float, default=3.0, help="maximum accepted jaw/cube, cube/table, and jaw/table penetration")
    args = parser.parse_args()
    if args.replay.resolve() == args.report.resolve():
        parser.error("replay and report must be different files")
    if not math.isfinite(args.max_penetration_mm) or args.max_penetration_mm <= 0:
        parser.error("max penetration must be a positive finite number")
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    if not math.isclose(model.opt.timestep, 0.002, abs_tol=1e-12):
        parser.error("scene timestep must be 0.002 seconds")
    if args.trajectory == "source":
        if not args.source:
            parser.error("--source is required when --trajectory source")
        source_digest = digest(args.source.read_bytes())
        if source_digest != SOURCE_SHA256:
            parser.error("source does not match the pinned episode data shard")
        rows = pq.ParquetFile(args.source).read(columns=["observation.state", "action", "episode_index"]).to_pydict()
        indices = [i for i, episode in enumerate(rows["episode_index"]) if episode == 0]
        if not indices:
            parser.error("source has no episode 0")
        actions = np.asarray([rows["action"][i] for i in indices], dtype=np.float64)
        initial = np.asarray(rows["observation.state"][indices[0]], dtype=np.float64)
        if actions.shape != (len(indices), 6) or initial.shape != (6,) or not np.isfinite(actions).all() or not np.isfinite(initial).all():
            parser.error("source state/actions must be finite six-element vectors")
    else:
        source_digest = digest(b"clean-ik-assembled-scene-v1")
        initial, actions = generate_clean_ik_trajectory(model)
    data = mujoco.MjData(model)
    initial_controls = policy_to_controls(initial)
    for name, value in zip(JOINT_NAMES, initial_controls):
        data.qpos[model.jnt(name).qposadr[0]] = value
    data.ctrl[:] = initial_controls
    observations, measurements = [], []
    stable_since, max_stable = None, 0.0
    max_height = float("-inf")
    min_jaw_distance = 0.0
    min_table_distance = 0.0
    min_jaw_table_distance = 0.0
    peak_jaw_force = 0.0
    cube_id = model.body("red_cube").id
    jaw_ids = {model.body(name).id for name in ("Fixed_Jaw", "Moving_Jaw")}
    table_id = model.geom("table").id
    step = 0

    def measure_step() -> None:
        nonlocal stable_since, max_stable, max_height, min_jaw_distance, min_table_distance, min_jaw_table_distance, peak_jaw_force
        mujoco.mj_kinematics(model, data)
        for contact_index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            body_a, body_b = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
            if table_id in (a, b) and (body_a in jaw_ids or body_b in jaw_ids):
                min_jaw_table_distance = min(min_jaw_table_distance, float(contact.dist))
            if cube_id not in (body_a, body_b):
                continue
            if body_a in jaw_ids or body_b in jaw_ids:
                min_jaw_distance = min(min_jaw_distance, float(contact.dist))
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, contact_index, force)
                peak_jaw_force = max(peak_jaw_force, float(np.linalg.norm(force[:3])))
            if table_id in (a, b):
                min_table_distance = min(min_table_distance, float(contact.dist))
        placed = is_placed(data, model)
        if placed:
            if stable_since is None:
                stable_since = float(data.time)
            max_stable = max(max_stable, float(data.time) - stable_since)
        else:
            stable_since = None
        height = float(data.body("red_cube").xpos[2])
        max_height = max(max_height, height)

    def record() -> None:
        obs = snapshot(model, data, step)
        touching = contacts(model, data)
        placed = is_placed(data, model)
        observations.append(obs)
        measurements.append({"obsId": obs["obsId"], "physicsStep": step, "simTime": float(data.time),
                             "contactJaws": touching, "cubePositionM": data.body("red_cube").xpos.tolist(),
                             "releasedPlacement": placed, "continuousPlacementSeconds": float(data.time) - stable_since if stable_since is not None else 0.0})

    measure_step()
    record()
    for tick, action in enumerate(actions, 1):
        boundary = math.ceil(tick / (CONTROL_HZ * model.opt.timestep) - 1e-10)
        if args.phase == "interval-start":
            data.ctrl[:] = policy_to_controls(action)
        while step < boundary - 1:
            mujoco.mj_step(model, data)
            step += 1
            measure_step()
        data.ctrl[:] = policy_to_controls(action)
        mujoco.mj_step(model, data)
        step += 1
        measure_step()
        record()

    both = [i for i, item in enumerate(measurements) if len(item["contactJaws"]) == 2]
    peak = max(range(len(measurements)), key=lambda i: measurements[i]["cubePositionM"][2])
    released = [i for i, item in enumerate(measurements) if item["continuousPlacementSeconds"] >= 1.0]
    initial_height = measurements[0]["cubePositionM"][2]
    lifted_after_contact = bool(both and any(item["cubePositionM"][2] >= initial_height + 0.045 for item in measurements[both[0]:]))
    penetration_ok = max(-min_jaw_distance, -min_table_distance, -min_jaw_table_distance) <= args.max_penetration_mm / 1000
    success = bool(both and lifted_after_contact and released and penetration_ok)
    candidate_indices = {"approach": max(0, both[0] - 1) if both else None,
                         "grasp": both[0] if both else None,
                         "lift": peak if lifted_after_contact else None,
                         "release": released[0] if released else None}
    image_metadata = {}
    if args.images and success:
        if args.phase != "browser" or len(set(candidate_indices.values())) != 4:
            parser.error("four images require a browser-phase rollout with distinct diagnostic observations")
        selected_indices = set(candidate_indices.values())
        if args.extra_sample_stride > 0:
            selected_indices.update(range(0, len(observations), args.extra_sample_stride))
        index_labels = {idx: label for label, idx in candidate_indices.items()}
        renderer = mujoco.Renderer(model, height=480, width=640)
        try:
            for index in sorted(selected_indices):
                label = index_labels.get(index, f"stride-{index}")
                obs = observations[index]
                data.qpos[:] = obs["qpos"]
                data.qvel[:] = 0
                restored = snapshot(model, data, obs["physicsStep"])
                for name in ("front", "wrist"):
                    if not np.allclose(restored["cameras"][name]["position"], obs["cameras"][name]["position"], rtol=0, atol=1e-10) or not np.allclose(restored["cameras"][name]["rotation"], obs["cameras"][name]["rotation"], rtol=0, atol=1e-10):
                        raise RuntimeError(f"restored camera mismatch: {label}/{name}")
                if any(not np.allclose(a["position"], b["position"], rtol=0, atol=1e-10) or not np.allclose(a["quaternion"], b["quaternion"], rtol=0, atol=1e-10) for a, b in zip(restored["geomPoses"], obs["geomPoses"])):
                    raise RuntimeError(f"restored geometry mismatch: {label}")
                obs["images"] = {}
                image_metadata[obs["obsId"]] = {}
                for name, camera in (("front", "top"), ("wrist", "wrist_cam")):
                    renderer.update_scene(data, camera=camera)
                    rgb = renderer.render().copy()
                    if rgb.shape != (480, 640, 3) or np.count_nonzero(np.max(rgb, axis=2) > 5) < 640 * 480 * 0.01:
                        raise RuntimeError(f"empty or invalid camera image: {label}/{name}")
                    buffer = io.BytesIO()
                    Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
                    content = buffer.getvalue()
                    with Image.open(io.BytesIO(content)) as decoded:
                        if decoded.size != (640, 480):
                            raise RuntimeError(f"invalid encoded dimensions: {label}/{name}")
                        decoded.load()
                    obs["images"][name] = "data:image/jpeg;base64," + base64.b64encode(content).decode("ascii")
                    image_metadata[obs["obsId"]][name] = {"sha256": digest(content), "bytes": len(content), "width": 640, "height": 480}
        finally:
            renderer.close()
    episode = {"schemaVersion": 1, "episodeId": "so100-episode-0-browser-timing", "source": {"model": "so100_tabletop", "engine": f"MuJoCo {mujoco.__version__}", "physicsTimestepSeconds": float(model.opt.timestep)},
               "coordinateConvention": "mujoco-z-up / three-y-up", "actionConvention": {"order": JOINT_NAMES, "armUnits": "radians in qpos", "gripperUnits": "radians in qpos"}, "observations": observations}
    encoded = json.dumps(episode, separators=(",", ":"), allow_nan=False).encode()
    asset_hashes = scene_assets(args.scene)
    asset_manifest = json.dumps(asset_hashes, sort_keys=True, separators=(",", ":")).encode()
    report = {"success": success, "dataset": "lerobot/svla_so100_pickplace", "revision": REVISION, "episode": 0,
              "sourceParquetSha256": source_digest, "sceneFilesSha256": asset_hashes,
              "sceneDigest": digest(asset_manifest), "replaySha256": digest(encoded), "replayBytes": len(encoded),
              "engine": f"MuJoCo {mujoco.__version__}", "physicsTimestepSeconds": float(model.opt.timestep),
              "controlHz": CONTROL_HZ, "controlPhase": ("action n applied immediately before the step crossing tick n+1; observation after that step" if args.phase == "browser" else "action n applied at the start of interval n; observation after the step crossing tick n+1"),
              "observations": len(observations), "twoJawContactFrames": len(both), "maxCubeHeightM": max_height,
              "liftedAtLeast45mmAfterContact": lifted_after_contact, "longestReleasedPlacementSeconds": max_stable,
              "maxJawCubePenetrationM": -min_jaw_distance, "maxCubeTablePenetrationM": -min_table_distance, "maxJawTablePenetrationM": -min_jaw_table_distance,
              "maxJawContactForceN": peak_jaw_force, "maxAllowedPenetrationM": args.max_penetration_mm / 1000, "penetrationAccepted": penetration_ok,
              "candidateObsIds": {label: measurements[index]["obsId"] if index is not None else None for label, index in candidate_indices.items()},
              "images": image_metadata,
              "measurements": measurements}
    args.replay.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.replay.write_bytes(encoded)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("measurements", "sceneFilesSha256")}, indent=2))
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
