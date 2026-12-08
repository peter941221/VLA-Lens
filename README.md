<div align="center">

# VLA-Lens

**A 75 FPS browser workbench for white-box Vision-Language-Action (VLA) policy inspection.**

Compare how multiple SmolVLA checkpoints attend, diverge, and roll out in 3D space—before putting weights on real hardware.

[![License](https://img.shields.io/badge/License-Apache_2.0-4fd1c5?style=flat-square)](LICENSE)
[![Renderer](https://img.shields.io/badge/Three.js-r186_WebGPU-a78bfa?style=flat-square)](package.json)
[![Physics](https://img.shields.io/badge/MuJoCo_WASM-4.1.0-f6ad55?style=flat-square)](package.json)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178c6?style=flat-square)](tsconfig.json)
[![Robot](https://img.shields.io/badge/Embodiment-SO--100-e8ecef?style=flat-square)](public/assets/so100/assembled_scene.xml)

[Overview](#overview) · [Quick Start](#quick-start) · [Decision Fork](#the-3-model-decision-fork) · [Bring Your Own Checkpoints](#bring-your-own-checkpoints) · [Architecture](#architecture) · [Verification](#development--verification)

</div>

---

## Overview

Offline action MSE rarely explains *why* one robot checkpoint clears a task while another stalls mid-transfer. **VLA-Lens** pairs an in-browser **MuJoCo WebAssembly** physics worker (`500 Hz` physics / `30 Hz` control) with a **Three.js WebGPU / TSL** viewport to inspect checkpoints side-by-side under identical visual and proprioceptive inputs.

- **Physics-Rolled Decision Forks (`+0.53 s`)** — All candidate policies roll forward `16` control ticks (`MjData` PD control) from the exact live arm state, fanning out from a shared starting point instead of teleporting joint targets.
- **Depth-Occluded 3D Attention** — SmolVLA `6×8` visual cross-attention grids are projected onto workspace geometry with linear view-space depth testing (padding rows stripped).
- **Dual GPU Monitoring PiPs** — View the scene from a fixed top-down `overhead` camera and a rigid 6-DoF `hand cam (rotating)` mounted along the gripper symmetry plane, or toggle **`Model input`** to audit the exact `640×480` frames sent to the policy.
- **Zero-Setup Demo + Live Bridge** — Opens immediately into a contact-validated 326-observation replay package, or connects to a local Python checkpoint over loopback HTTP (`127.0.0.1:8765`).

```text
  Identical Observation (t): Front + Wrist JPEG (640×480) + 6-DoF Joint State
                                        │
          ┌─────────────────────────────┼─────────────────────────────┐
          ▼                             ▼                             ▼
  [REAL-FT · orange]            [RETARGET · purple]           [SIM-FT · cyan]
  real hardware 20k             prior-scene sim 1k            current-scene 1k
          │                             │                             │
          └─────────────────────────────┼─────────────────────────────┘
                                        ▼
               16-Tick MuJoCo Physics Rollout (+0.53 s Future Horizon)
             + Full-Chain X-Ray Ghosts + Modal Mass (F/W/S/L/P) + err vs GT
```

---

## Quick Start

```powershell
npm install
npm run dev
```

Open the local URL printed by Vite (default: `http://127.0.0.1:5173/`). Once the MuJoCo WASM worker initializes, VLA-Lens automatically loads the bundled 3-model inspection package (`public/demos/004_whitebox_inspection.json`) at **`step 0` (`home`)**.

> [!TIP]
> **Smooth Viewport Navigation**: Drag in the 3D scene to orbit (the optical reticle cursor hides automatically while dragging), scroll to zoom with frame-rate-independent damping, or click **`Fork tour`** to cycle through all four manipulation milestones (`01 APPROACH` → `02 GRASP` → `03 LIFT` → `04 RELEASE`).

### Controls Reference

| Control | Function |
| :--- | :--- |
| **`Play` / `Pause`** | Continuous interpolated playback across 326 observations (`75 FPS` WebGPU render) |
| **`Fork tour`** | Guided 2.5 s tour stepping through all 4 validated task milestones |
| **`01..04` Pills / Timeline Markers** | Jump directly to `APPROACH`, `GRASP`, `LIFT`, or `RELEASE` |
| **Left HUD Model Cards** | Click `RETARGET`, `REAL-FT`, or `SIM-FT` to switch the projected 3D attention heatmap |
| **`Studio 60fps` / `Model input`** | Switch the bottom dock between studio monitoring views and exact policy camera inputs |
| **`Load replay`** | Load any custom validated white-box inspection JSON package |

---

## The 3-Model Decision Fork

Every replay contrasts one **Ground-Truth Arm** against three **Real Forward-Inference Models**:

- **Solid White Arm** — Executes the physically validated `clean-ik` trajectory in `public/assets/so100/assembled_scene.xml` (`126` two-jaw contact frames, `0.00 mm` jaw-to-table penetration, `2.734 s` settled placement).
- **Three X-Ray Ghost Arms** — Full kinematic chains (`Rotation_Pitch` through `Moving_Jaw`) rolled forward `16` control steps (`0.533 s`) in MuJoCo from each sampled observation using a fixed deterministic diffusion noise seed (`1000`) and identical JPEG input bytes:

| Model | Color | Checkpoint Origin | Endpoint Error vs. GT (`step 0` → `LIFT` → `END`) | Diagnostic Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`REAL-FT`** | `#f6ad55` Orange | `lerobot/svla_so100_pickplace` (20k real-hardware FT) | `100 mm` → `133 mm` → `205 mm` | Locates the cube side, then stalls mid-table due to **Sim-to-Real domain shift**. |
| **`RETARGET`** | `#a78bfa` Purple | `vla_lens_retarget_004` (1k prior-sim FT) | `43 mm` → `93 mm` → `133 mm` | Tracks partway across the table from `home`, but misses final box alignment. |
| **`SIM-FT`** | `#4fd1c5` Cyan | `vla_lens_sim_clean_ik` (1k current-scene FT) | **`6 mm` → `37 mm` → `3 mm`** | Leads cleanly `+0.53 s` ahead along approach, lift, transfer, and release. |

---

## Bring Your Own Checkpoints

You can evaluate your own SmolVLA / LeRobot checkpoints either **offline** (multi-model 3D fork comparison) or **online** (live closed-loop browser control).

### Workflow A — Offline 3-Model Comparison (`Load replay`)

Requires Python MuJoCo (`3.3.7+`) and LeRobot (`56d1c5b1829bb3f06e719f1bd80441bb117de77d`) in WSL2 with `MUJOCO_GL=egl`.

1. **Record a physically validated reference rollout with strided camera images**:
   ```bash
   MUJOCO_GL=egl python scripts/export_whitebox_expert.py \
     --scene public/assets/so100/assembled_scene.xml \
     --replay gitignore/004_whitebox_strided_replay.json \
     --report gitignore/004_whitebox_strided_report.json \
     --images --extra-sample-stride 10
   ```

2. **Extract eager cross-attention & 16-tick physics rollouts for any 3 checkpoints**:
   ```bash
   MUJOCO_GL=egl HF_HOME=/path/to/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
   python scripts/export_smolvla_whitebox_replay.py \
     --replay gitignore/004_whitebox_strided_replay.json \
     --report gitignore/004_whitebox_strided_report.json \
     --scene public/assets/so100/assembled_scene.xml \
     --model retarget /path/to/checkpoint_a \
     --model real020000 /path/to/checkpoint_b \
     --model sim001000 /path/to/checkpoint_c \
     --output gitignore/custom_inspection.json
   ```

3. **Verify image digests, attention mass conservation, and MuJoCo forward kinematics**:
   ```bash
   MUJOCO_GL=egl python scripts/validate_whitebox_replay.py \
     --inspection gitignore/custom_inspection.json \
     --replay gitignore/004_whitebox_strided_replay.json \
     --report gitignore/004_whitebox_strided_report.json \
     --scene public/assets/so100/assembled_scene.xml
   ```

4. Click **`Load replay`** in the browser right panel and select `gitignore/custom_inspection.json`.

### Workflow B — Live Closed-Loop Control (`Start SmolVLA`)

> [!IMPORTANT]
> Closed-loop control stays intentionally disabled for un-adapted `lerobot/smolvla_base`. Provide a task-finetuned checkpoint and set `VLA_LENS_ENABLE_POLICY_CONTROL=1`.

1. Start the loopback inference bridge in WSL2:
   ```bash
   VLA_LENS_SMOLVLA_MODEL=/path/to/your/pretrained_model \
   VLA_LENS_ENABLE_POLICY_CONTROL=1 \
   VLA_LENS_SMOLVLA_PORT=8765 \
   python scripts/smolvla_bridge.py
   ```
2. In the browser, expand **`Engineering & live bridge`**, click **`Reset to live`**, optionally adjust the **Task** prompt, and click **`Start SmolVLA`**.

---

## Architecture

```text
VLA-Lens/
├── public/
│   ├── assets/so100/          # Pinned SO-100 Menagerie MJCF, STLs & assembled_scene.xml
│   ├── assets/wasm/           # MuJoCo WASM 4.1.0 runtime
│   └── demos/                 # Default 3-model inspection package (004_whitebox_inspection.json)
├── src/
│   ├── main.ts                # WebGPURenderer + TSL shaders, smooth orbit/zoom, PiPs & HUD
│   ├── physics.worker.ts      # Off-thread MuJoCo 500 Hz physics & 30 Hz action-chunk queue
│   ├── inspection.ts          # Fork metrics (err vs GT), continuous bracket interpolation, anchors
│   ├── replay.ts              # Strict schema, step ordering & image digest validation
│   ├── projection.ts          # View-space linear depth projection helpers
│   ├── attention.ts           # 6×8 cross-attention RGBA texture packing
│   ├── studio.ts              # Isolated STUDIO_LAYER lighting, table grid & backdrop
│   └── styles.css             # Swiss Editorial UI & custom optical-reticle cursor
├── scripts/
│   ├── export_whitebox_expert.py          # Clean-IK expert rollout & 16-tick physics fork helper
│   ├── export_smolvla_whitebox_replay.py  # Multi-checkpoint eager attention & target extraction
│   ├── validate_whitebox_replay.py        # Standalone Python verification of exported replays
│   ├── smolvla_bridge.py                  # Loopback HTTP server for live browser inference
│   ├── build_so100_scene.py               # Scene compiler around pinned Menagerie XML
│   └── validate_so100_scene.mjs           # Node + MuJoCo WASM scene/actuator smoke test
└── tests/                     # 33 Node test suites covering action, replay, attention & inspection
```

---

## Development & Verification

```powershell
npm run check          # TypeScript static typecheck
npm test               # 33 unit tests + MuJoCo WASM SO-100 scene check
npm run build          # Typecheck + production Vite bundle
npm run validate:so100 # Standalone MuJoCo WASM XML/joint/actuator verification
```

<details>
<summary>Scene maintenance &amp; development diagnostics details</summary>

- **Rebuilding scene XML**: Run `python scripts/build_so100_scene.py` (requires Python MuJoCo 3.3.7) after editing pinned Menagerie assets, then verify with `npm run validate:so100`.
- **Loopback diagnostics**: During `npm run dev`, `scripts/diagnostics_middleware.mjs` records bounded lifecycle/renderer events (no image bytes or weights) to `gitignore/004_browser_diagnostics.jsonl` (capped at 5 MB; disabled in static `npm run build` outputs).

</details>

---

## Acknowledgments & License

- Robot geometry and kinematics are adapted from [`google-deepmind/mujoco_menagerie/trs_so_arm100`](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Policy diagnostics target [LeRobot SmolVLA](https://huggingface.co/docs/lerobot/smolvla).
- Licensed under the [Apache License 2.0](LICENSE).
