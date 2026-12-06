"""Local SmolVLA inference bridge for VLA-Lens.

The bridge intentionally binds to loopback only. It accepts one observation
JSON object and returns a postprocessed action chunk in the SO-100/SO-101
six-joint order. Install and run it inside the WSL2 environment that contains
LeRobot and the SmolVLA dependencies.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
from PIL import Image

from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame

HOST = "127.0.0.1"
PORT = int(os.environ.get("VLA_LENS_SMOLVLA_PORT", "8765"))
MODEL_ID = os.environ.get("VLA_LENS_SMOLVLA_MODEL", "lerobot/smolvla_base")
DEVICE = torch.device(os.environ.get("VLA_LENS_SMOLVLA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
CONTROL_ENABLED = os.environ.get("VLA_LENS_ENABLE_POLICY_CONTROL", "0") == "1" and MODEL_ID != "lerobot/smolvla_base"
JOINT_NAMES = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll", "main_gripper"]

ACTION_FEATURE = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
STATE_FEATURE = {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES}
IMAGE_FEATURE = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
DATASET_FEATURES = {
    "action": ACTION_FEATURE,
    "observation.state": STATE_FEATURE,
    "observation.images.camera1": IMAGE_FEATURE,
    "observation.images.camera2": IMAGE_FEATURE,
}

print(f"loading {MODEL_ID} on {DEVICE}", flush=True)
POLICY = SmolVLAPolicy.from_pretrained(MODEL_ID).to(DEVICE).eval()
PREPROCESS, POSTPROCESS = make_pre_post_processors(
    POLICY.config,
    MODEL_ID,
    preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
)
INFERENCE_LOCK = threading.Lock()
print(f"ready {MODEL_ID} on {DEVICE}", flush=True)


def decode_image(data_url: str) -> np.ndarray:
    if not isinstance(data_url, str) or "," not in data_url or not data_url.startswith("data:image/"):
        raise ValueError("camera image must be an inline data URL")
    payload = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB").resize((640, 480)))


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    state = payload.get("state")
    if not isinstance(state, list) or len(state) != 6 or any(not isinstance(value, (int, float)) for value in state):
        raise ValueError("state must contain six numeric values")
    raw = {name: float(value) for name, value in zip(JOINT_NAMES, state)}
    raw["camera1"] = decode_image(payload["front"])
    raw["camera2"] = decode_image(payload["wrist"])
    frame = build_inference_frame(raw, DEVICE, DATASET_FEATURES, task=str(payload.get("task", "")), robot_type="so101_follower")
    batch = PREPROCESS(frame)
    started = time.perf_counter()
    with INFERENCE_LOCK, torch.inference_mode():
        output = POLICY.predict_action_chunk(batch)
        action_chunk = output["action"] if isinstance(output, dict) else output
        action_chunk = POSTPROCESS(action_chunk).detach().to("cpu").numpy()
    return {
        "source": MODEL_ID,
        "device": str(DEVICE),
        "controlEnabled": CONTROL_ENABLED,
        "latencyMs": round((time.perf_counter() - started) * 1000, 3),
        "firstActionTick": payload.get("applyTick"),
        "actions": action_chunk[0].tolist(),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:4178")
        self.end_headers()
        self.wfile.write(encoded)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:4178")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ready", "model": MODEL_ID, "device": str(DEVICE), "controlEnabled": CONTROL_ENABLED})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/predict":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 40 * 1024 * 1024:
                raise ValueError("request exceeds 40 MB")
            result = predict(json.loads(self.rfile.read(length)))
            self._send(200, result)
        except Exception as error:  # Keep protocol errors visible to the browser.
            traceback.print_exc()
            self._send(400, {"error": str(error)})

    def log_message(self, format: str, *args: object) -> None:
        print(f"bridge: {format % args}", flush=True)


if __name__ == "__main__":
    print(f"listening on http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
