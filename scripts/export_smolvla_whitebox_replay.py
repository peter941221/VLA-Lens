"""Add sampled SmolVLA expert cross-attention and target poses to an M1 replay.

Run in the pinned LeRobot environment. Inputs are decoded from the replay's
embedded bytes, and a fixed CPU-generated noise tensor is reused per frame.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import subprocess
import types
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image
from huggingface_hub import snapshot_download
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame

from evaluate_smolvla_closed_loop import JOINT_NAMES, policy_to_controls, state_degrees
from export_whitebox_expert import digest, rollout_target_poses, scene_assets

TASK = "Pick up the cube and place it in the box."
FEATURE_NAMES = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll", "main_gripper"]
SCALAR = {"dtype": "float32", "shape": (6,), "names": FEATURE_NAMES}
IMAGE = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
FEATURES = {"action": SCALAR, "observation.state": SCALAR, "observation.images.camera1": IMAGE, "observation.images.camera2": IMAGE}
LAYERS = list(range(1, 16, 2))
STEPS = [7, 8, 9]


def files_digest(files: list[Path], root: Path) -> tuple[str, dict[str, str]]:
    manifest = {str(path.relative_to(root)): digest(path.read_bytes()) for path in sorted(files)}
    return digest(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()), manifest


def image_bytes(url: str) -> bytes:
    if not url.startswith("data:image/jpeg;base64,"):
        raise ValueError("expected an embedded JPEG")
    return base64.b64decode(url.split(",", 1)[1], validate=True)


class CrossAttentionCapture:
    """Intercept the eager probability before its value-dtype conversion."""

    def __init__(self, policy: SmolVLAPolicy):
        self.model = policy.model
        self.expert = self.model.vlm_with_expert
        self.step = -1
        self.layer = None
        self.samples: list[tuple[int, int, torch.Tensor]] = []
        self.prefix_mask = None
        self.image_lengths: list[int] = []

    def __enter__(self):
        self.old_cross = self.expert.forward_cross_attn_layer
        self.old_interface = self.expert.get_attention_interface
        self.old_denoise = self.model.denoise_step
        self.old_prefix = self.model.embed_prefix
        self.old_image = self.expert.embed_image

        def denoise(_model, *args, **kwargs):
            self.step += 1
            return self.old_denoise(*args, **kwargs)

        def cross(_expert, *args, **kwargs):
            self.layer = args[2] if len(args) > 2 else kwargs["layer_idx"]
            try:
                return self.old_cross(*args, **kwargs)
            finally:
                self.layer = None

        def image(_expert, *args, **kwargs):
            output = self.old_image(*args, **kwargs)
            self.image_lengths.append(output.shape[1])
            return output

        def prefix(_model, *args, **kwargs):
            output = self.old_prefix(*args, **kwargs)
            self.prefix_mask = output[1].detach().cpu().clone()
            return output

        def interface(_expert):
            return self.attention if self.layer is not None else self.old_interface()

        self.model.denoise_step = types.MethodType(denoise, self.model)
        self.model.embed_prefix = types.MethodType(prefix, self.model)
        self.expert.forward_cross_attn_layer = types.MethodType(cross, self.expert)
        self.expert.get_attention_interface = types.MethodType(interface, self.expert)
        self.expert.embed_image = types.MethodType(image, self.expert)
        return self

    def __exit__(self, *_exc):
        self.model.denoise_step = self.old_denoise
        self.model.embed_prefix = self.old_prefix
        self.expert.forward_cross_attn_layer = self.old_cross
        self.expert.get_attention_interface = self.old_interface
        self.expert.embed_image = self.old_image

    def attention(self, mask, batch_size, head_dim, query, key, value):
        heads = self.expert.num_attention_heads
        kv_heads = self.expert.num_key_value_heads
        groups = heads // kv_heads
        length = key.shape[1]
        key = key[:, :, :, None, :].expand(batch_size, length, kv_heads, groups, head_dim).reshape(batch_size, length, heads, head_dim)
        value = value[:, :, :, None, :].expand(batch_size, length, kv_heads, groups, head_dim).reshape(batch_size, length, heads, head_dim)
        query = query.to(dtype=torch.float32).transpose(1, 2)
        key = key.to(dtype=torch.float32).transpose(1, 2)
        weights = torch.matmul(query, key.transpose(2, 3))
        weights *= head_dim**-0.5
        weights = weights.to(dtype=torch.float32)
        probs = torch.nn.functional.softmax(torch.where(mask[:, None, :, :], weights, torch.finfo(weights.dtype).min), dim=-1)
        if self.step in STEPS and self.layer in LAYERS:
            if batch_size != 1 or probs.shape[2] < 16:
                raise ValueError("unexpected attention batch/action dimensions")
            self.samples.append((self.step, self.layer, probs[0, :, :16, :].mean(dim=(0, 1)).detach().cpu()))
        probs = probs.to(dtype=value.dtype)
        output = torch.matmul(probs, value.permute(0, 2, 1, 3))
        return output.permute(0, 2, 1, 3).reshape(batch_size, -1, heads * head_dim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--model", nargs=2, action="append", metavar=("ID", "PATH"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(args.model) != 3 or len({model[0] for model in args.model}) != 3:
        parser.error("provide three distinct --model ID PATH entries")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    replay_bytes = args.replay.read_bytes()
    asset_hashes = scene_assets(args.scene)
    asset_digest = digest(json.dumps(asset_hashes, sort_keys=True, separators=(",", ":")).encode())
    if not report["success"] or not report.get("penetrationAccepted", False) or report["replaySha256"] != digest(replay_bytes) or report["sceneFilesSha256"] != asset_hashes or report["sceneDigest"] != asset_digest:
        raise ValueError("report, replay and scene do not match a successful rollout")
    episode = json.loads(replay_bytes)
    selected = {obs["obsId"]: obs for obs in episode["observations"] if "images" in obs}
    if not set(report["candidateObsIds"].values()).issubset(selected):
        raise ValueError("missing required stage anchor observations with images")
    scene = mujoco.MjModel.from_xml_path(str(args.scene))
    for obs in selected.values():
        for name in ("front", "wrist"):
            if digest(image_bytes(obs["images"][name])) != report["images"][obs["obsId"]][name]["sha256"]:
                raise ValueError("embedded image differs from validated bytes")
    revision = subprocess.check_output(["git", "-C", str(Path(__import__("lerobot").__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip()
    if revision != "56d1c5b1829bb3f06e719f1bd80441bb117de77d":
        raise ValueError(f"unexpected LeRobot revision: {revision}")
    registry = []
    all_values = []
    for model_id, model_path in args.model:
        root = Path(model_path).resolve()
        weight_digest, weight_files = files_digest(sorted(root.glob("*.safetensors")), root)
        processor_files = [path for path in root.rglob("*") if path.is_file() and ("processor" in path.name or "tokenizer" in path.parts or path.name == "config.json")]
        if not weight_files or not processor_files:
            raise ValueError(f"missing model or processor files: {root}")
        print(f"Loading {model_id}", flush=True)
        policy = SmolVLAPolicy.from_pretrained(str(root)).to(args.device).eval()
        pre, post = make_pre_post_processors(policy.config, str(root), preprocessor_overrides={"device_processor": {"device": args.device}})
        tokenizers = [step.input_tokenizer for step in pre.steps if getattr(step, "input_tokenizer", None) is not None]
        if len(tokenizers) != 1:
            raise ValueError(f"expected exactly one input tokenizer: {model_id}")
        tokenizer_source = str(tokenizers[0].name_or_path)
        tokenizer_root = Path(tokenizer_source)
        if not tokenizer_root.is_dir():
            tokenizer_root = Path(snapshot_download(tokenizer_source, local_files_only=True))
        tokenizer_files = [path for path in tokenizer_root.iterdir() if path.is_file() and (any(part in path.name for part in ("tokenizer", "special_tokens", "added_tokens", "chat_template", "vocab", "merges")) or path.suffix == ".model")]
        if not tokenizer_files:
            raise ValueError(f"no source files found for input tokenizer: {tokenizer_source}")
        source_label = str(tokenizer_root.relative_to(root)) if tokenizer_root.is_relative_to(root) else tokenizer_source if not Path(tokenizer_source).is_absolute() else tokenizer_root.name
        _, processor_manifest = files_digest(processor_files, root)
        processor_manifest.update({f"input-tokenizer/{path.name}": digest(path.read_bytes()) for path in sorted(tokenizer_files)})
        processor_digest = digest(json.dumps(processor_manifest, sort_keys=True, separators=(",", ":")).encode())
        if policy.config.empty_cameras != 0 or policy.model.add_image_special_tokens or policy.config.num_steps != 10:
            raise ValueError(f"unsupported model camera/token/denoising config: {model_id}")
        registry.append({"modelId": model_id, "weightDigest": weight_digest, "weightFiles": weight_files,
                         "processorDigest": processor_digest, "processorFiles": processor_manifest, "tokenizerSource": source_label, "tokenizerSnapshot": tokenizer_root.name, "lerobotRevision": revision})
        for ordinal, obs in enumerate(selected.values()):
            data = mujoco.MjData(scene)
            data.qpos[:] = obs["qpos"]
            mujoco.mj_forward(scene, data)
            raw = {name: value for name, value in zip(FEATURE_NAMES, state_degrees(data, scene))}
            for key, name in (("camera1", "front"), ("camera2", "wrist")):
                with Image.open(io.BytesIO(image_bytes(obs["images"][name]))) as img:
                    if img.size != (640, 480):
                        raise ValueError("invalid input image dimensions")
                    raw[key] = np.array(img.convert("RGB"))
            batch = pre(build_inference_frame(raw, torch.device(args.device), FEATURES, task=TASK, robot_type="so100_follower"))
            present = [key for key in policy.config.image_features if key in batch]
            if present != ["observation.images.camera1", "observation.images.camera2"]:
                raise ValueError(f"unexpected configured camera order: {present}")
            lang_mask = batch["observation.language.attention_mask"][0].detach().cpu().bool()
            shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
            # Reuse the same deterministic CPU noise tensor across frames so flow-matching
            # previews do not jitter randomly between neighboring observations.
            noise = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(1000), dtype=torch.float32)
            noise_digest = digest(noise.numpy().tobytes())
            with torch.inference_mode():
                policy.reset()
                reference = policy.predict_action_chunk(batch, noise=noise.clone())
                reference_post = post(reference.clone())
                policy.reset()
                with CrossAttentionCapture(policy) as capture:
                    result = policy.predict_action_chunk(batch, noise=noise.clone())
                output = post(result.clone())
            raw_delta = float((reference - result).abs().max().item())
            post_delta = float((reference_post - output).abs().max().item())
            if raw_delta >= 1e-6 or post_delta >= 1e-6:
                raise ValueError(f"attention capture changed actions: {raw_delta}, {post_delta}")
            if capture.image_lengths != [64, 64] or sorted((step, layer) for step, layer, _ in capture.samples) != [(step, layer) for step in STEPS for layer in LAYERS]:
                raise ValueError("unexpected image token lengths or attention capture coverage")
            vector = torch.stack([sample for _, _, sample in capture.samples]).mean(dim=0).numpy().astype(np.float64)
            prefix_mask = capture.prefix_mask[0].numpy().astype(bool)
            lang_end = 128 + len(lang_mask)
            if len(vector) != len(prefix_mask) or not prefix_mask[:128].all() or not np.array_equal(prefix_mask[128:lang_end], lang_mask.numpy()) or not prefix_mask[lang_end] or prefix_mask[lang_end + 1:].any():
                raise ValueError("unexpected prefix token masks")
            front, wrist = vector[:64].reshape(8, 8), vector[64:128].reshape(8, 8)
            mass = {"front": float(front[2:].sum()), "wrist": float(wrist[2:].sum()), "language": float(vector[128:lang_end][lang_mask.numpy()].sum()), "state": float(vector[lang_end]), "padding": float(front[:2].sum() + wrist[:2].sum())}
            if abs(sum(mass.values()) - 1) > 1e-5:
                raise ValueError(f"attention mass does not sum to one: {mass}")
            actions = output[0, :16, :].detach().cpu().numpy().astype(np.float64)
            if actions.shape != (16, 6) or not np.isfinite(actions).all():
                raise ValueError("invalid postprocessed actions")
            signals = {name: {"width": 8, "height": 6, "origin": "top-left", "values": grid[2:].ravel().tolist(), "paddingMass": float(grid[:2].sum())} for name, grid in (("front", front), ("wrist", wrist))}
            all_values.extend(signals["front"]["values"] + signals["wrist"]["values"])
            obs.setdefault("modelResults", {})[model_id] = {
                "inputImageDigests": {name: report["images"][obs["obsId"]][name]["sha256"] for name in ("front", "wrist")},
                "noiseDigest": noise_digest, "noiseSeed": 1000,
                "attention": {"phase": "expert-cross-attention-denoising", "layers": LAYERS, "denoiseSteps": STEPS, "actionIndices": list(range(16)), "probabilityPrecision": "float32",
                              "tokenSpans": {"front": [0, 64], "wrist": [64, 128], "language": [128, lang_end], "state": [lang_end, lang_end + 1]}, "prefixValidMask": prefix_mask.tolist()},
                "signals": signals, "mass": mass, "actions": actions.tolist(), "targetPoses": rollout_target_poses(scene, obs, actions),
                "captureComparison": {"rawMaxAbsoluteDifference": raw_delta, "postprocessedMaxAbsoluteDifference": post_delta}}
            print(f"  {obs['obsId']}: raw delta {raw_delta:.3g}, post delta {post_delta:.3g}", flush=True)
        del policy, pre, post
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    episode["inspection"] = {"sceneDigest": report["sceneDigest"], "replayDigest": report["replaySha256"], "engineVersion": report["engine"], "controlHz": 30,
                             "controlPhase": report["controlPhase"], "task": TASK, "imageEncoding": "jpeg", "attentionScale": [0, max(all_values)],
                             "actionOrder": JOINT_NAMES, "actionUnits": ["degrees"] * 5 + ["percent"], "models": registry,
                             "physicalValidation": {key: report[key] for key in ("maxJawCubePenetrationM", "maxCubeTablePenetrationM", "maxAllowedPenetrationM")},
                             "stages": report["candidateObsIds"], "noise": "torch CPU float32 randn; fixed seed 1000", "torchVersion": torch.__version__}
    output = json.dumps(episode, separators=(",", ":"), allow_nan=False).encode()
    if len(output) > 10_000_000:
        raise ValueError(f"inspection replay exceeds 10 MB: {len(output)} bytes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    print(json.dumps({"output": str(args.output), "sha256": digest(output), "bytes": len(output), "baseBytes": len(replay_bytes), "resultBytes": len(output) - len(replay_bytes)}), flush=True)


if __name__ == "__main__":
    main()
