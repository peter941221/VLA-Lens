"""Evaluate a local SmolVLA bridge on episodes excluded from training.

The script intentionally reports first-action error only. It is a diagnostic
for action generalisation, not a pick-and-place success-rate test.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def image_url(tensor: object) -> str:
    array = tensor.numpy().transpose(1, 2, 0)
    pixels = (np.clip(array, 0, 1) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def predict(endpoint: str, payload: dict[str, object]) -> tuple[np.ndarray, float]:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.load(response)
    actions = np.asarray(body["actions"], dtype="float32")
    return (actions[0] if actions.ndim == 2 else actions), (time.perf_counter() - started) * 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="local LeRobot snapshot")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--episodes", nargs="+", type=int, default=list(range(40, 50)))
    parser.add_argument("--samples-per-episode", type=int, default=11)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8765/predict")
    args = parser.parse_args()

    arm_errors: list[np.ndarray] = []
    jaw_errors: list[float] = []
    arm_hold_errors: list[np.ndarray] = []
    jaw_hold_errors: list[float] = []
    latencies: list[float] = []
    for episode in args.episodes:
        dataset = LeRobotDataset(
            "lerobot/svla_so100_pickplace",
            root=args.root,
            episodes=[episode],
            revision=args.revision,
            download_videos=False,
        )
        indices = np.linspace(0, len(dataset) - 1, args.samples_per_episode, dtype=int)
        episode_errors = []
        for index in indices:
            sample = dataset[int(index)]
            state = sample["observation.state"].numpy()
            target = sample["action"].numpy()
            payload = {
                "state": state.tolist(),
                "front": image_url(sample["observation.images.top"]),
                "wrist": image_url(sample["observation.images.wrist"]),
                "task": sample["task"],
                "applyTick": int(sample["frame_index"]),
            }
            action, latency = predict(args.endpoint, payload)
            error = np.abs(action - target)
            arm_errors.append(error[:5])
            jaw_errors.append(float(error[5]))
            arm_hold_errors.append(np.abs(state[:5] - target[:5]))
            jaw_hold_errors.append(float(abs(state[5] - target[5])))
            episode_errors.append(float(error[:5].mean()))
            latencies.append(latency)
        print(json.dumps({"episode": episode, "armMaeDegrees": float(np.mean(episode_errors))}))

    arm = np.asarray(arm_errors)
    arm_hold = np.asarray(arm_hold_errors)
    jaw = np.asarray(jaw_errors)
    jaw_hold = np.asarray(jaw_hold_errors)
    print(
        json.dumps(
            {
                "samples": len(arm),
                "arm_mae_degrees": float(arm.mean()),
                "arm_hold_mae_degrees": float(arm_hold.mean()),
                "arm_baseline_improvement_degrees": float(arm_hold.mean() - arm.mean()),
                "arm_p90_frame_mae_degrees": float(np.percentile(arm.mean(axis=1), 90)),
                "jaw_mae_percent": float(jaw.mean()),
                "jaw_hold_mae_percent": float(jaw_hold.mean()),
                "latency_mean_ms": float(np.mean(latencies)),
                "latency_p90_ms": float(np.percentile(latencies, 90)),
                "joint_arm_mae_degrees": arm.mean(axis=0).round(4).tolist(),
            }
        )
    )


if __name__ == "__main__":
    main()
