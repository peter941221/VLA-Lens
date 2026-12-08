"""Independently check a white-box export against its source replay and scene."""

import argparse
import base64
import io
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from export_whitebox_expert import digest, rollout_target_poses, scene_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--allow-unvalidated-contact", action="store_true", help="inspect an older package without accepting its physical contacts")
    args = parser.parse_args()
    raw = args.inspection.read_bytes()
    episode = json.loads(raw)
    source_bytes = args.replay.read_bytes()
    source = json.loads(source_bytes)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    contact_validated = bool(report.get("penetrationAccepted") and episode.get("inspection", {}).get("physicalValidation"))
    if not contact_validated and not args.allow_unvalidated_contact:
        raise ValueError("contact penetration has not passed validation")
    if not report["success"] or report["replaySha256"] != digest(source_bytes) or episode["inspection"]["replayDigest"] != digest(source_bytes):
        raise ValueError("source replay and successful report do not match")
    assets = scene_assets(args.scene)
    scene_digest = digest(json.dumps(assets, sort_keys=True, separators=(",", ":")).encode())
    if report["sceneFilesSha256"] != assets or report["sceneDigest"] != scene_digest or episode["inspection"]["sceneDigest"] != scene_digest:
        raise ValueError("scene and report digests do not match")
    if len(raw) > 10_000_000 or len(episode["observations"]) != len(source["observations"]):
        raise ValueError("inspection size or observation count is invalid")
    model_ids = {model["modelId"] for model in episode["inspection"]["models"]}
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    diagnosed = 0
    max_position_error = max_rotation_error = 0.0
    for obs, original in zip(episode["observations"], source["observations"], strict=True):
        base = {key: value for key, value in obs.items() if key != "modelResults"}
        if base != original:
            raise ValueError(f"source observation changed: {original['obsId']}")
        if "modelResults" not in obs:
            continue
        diagnosed += 1
        if set(obs["modelResults"]) != model_ids:
            raise ValueError("model registry mismatch")
        image_digests = {}
        for name in ("front", "wrist"):
            encoded = base64.b64decode(obs["images"][name].split(",", 1)[1], validate=True)
            image_digests[name] = digest(encoded)
            if image_digests[name] != report["images"][obs["obsId"]][name]["sha256"]:
                raise ValueError("input image differs from report")
            with Image.open(io.BytesIO(encoded)) as image:
                if image.size != (640, 480):
                    raise ValueError("invalid image dimensions")
                image.load()
        noise_digests = set()
        for result in obs["modelResults"].values():
            if result["inputImageDigests"] != image_digests:
                raise ValueError("model input does not match image bytes")
            noise_digests.add(result["noiseDigest"])
            if max(result["captureComparison"].values()) >= 1e-6:
                raise ValueError("attention capture changed actions")
            if abs(sum(result["mass"].values()) - 1) > 1e-5:
                raise ValueError("attention mass is not conserved")
            for name in ("front", "wrist"):
                signal = result["signals"][name]
                if len(signal["values"]) != 48 or abs(sum(signal["values"]) - result["mass"][name]) > 1e-5:
                    raise ValueError("invalid camera attention mass")
            if abs(sum(result["signals"][name]["paddingMass"] for name in ("front", "wrist")) - result["mass"]["padding"]) > 1e-5:
                raise ValueError("invalid padding mass")
            expected_targets = {item["actionIndex"]: item["robotGeomTransforms"] for item in rollout_target_poses(model, obs, result["actions"])}
            for target in result["targetPoses"]:
                expected = {geom["id"]: geom for geom in expected_targets[target["actionIndex"]]}
                for geom in target["robotGeomTransforms"]:
                    ref_geom = expected[geom["id"]]
                    max_position_error = max(max_position_error, float(np.max(np.abs(np.asarray(ref_geom["position"]) - geom["position"]))))
                    max_rotation_error = max(max_rotation_error, float(np.max(np.abs(np.asarray(ref_geom["quaternion"]) - geom["quaternion"]))))
        if len(noise_digests) != 1:
            raise ValueError("models use different noise")
    if diagnosed < 4 or diagnosed != len(report["images"]) or max_position_error > 1e-10 or max_rotation_error > 1e-10:
        raise ValueError("diagnostic count or target pose mismatch")
    print(json.dumps({"sha256": digest(raw), "bytes": len(raw), "diagnosticObservations": diagnosed, "models": sorted(model_ids), "contactValidated": contact_validated, "maxPositionErrorM": max_position_error, "maxQuaternionError": max_rotation_error}, indent=2))


if __name__ == "__main__":
    main()
