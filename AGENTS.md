# VLA-Lens contributor guide

## 1. Project overview

VLA-Lens is an early-stage browser workbench for inspecting vision-language-action policies. The first planned milestone is a simulation replay viewer. The technical design proposes Three.js and MuJoCo. Runtime dependencies are pending implementation.

## 2. Commands

Use `npm install`, `npm run check`, `npm test`, and `npm run build`. Run `python scripts/build_so101_scene.py` after changing pinned SO-101 assets. Use `git status --short --branch` to inspect the checkout and `git diff --cached --check` to check staged whitespace.

## 3. Project structure

`README.md` is the public overview. The local `gitignore/` directory contains working design material. The root `.gitignore` excludes that directory and the local project notes.

## 4. Coding conventions and review

Tie replay overlays to the observation that generated them. Measure frame rate, simulation time, and policy latency separately on a named hardware and browser configuration.

Use a fixed timestep for physics and separate clocks for rendering and policy actions. Preserve the SO-101 environment's action order, units, and control rate at the policy boundary. Use the same action conversion for previews and execution.

The technical plan uses `WebGPURenderer` with TSL for custom materials. Compare projective occlusion in linear view-space meters. Apply an explicit MuJoCo Z-up to Three.js Y-up transform, keep the SO-101 camera baseline at `640x480`, and verify readback origin and row stride on both backends. Index delayed action chunks by actual control tick minus first intended control tick. [Technical design and development plan](gitignore/VLA-Lens_Technical_Plan.md)

## 5. Git and review

The default branch is `main`. Review staged filenames and content before public commits and pushes. Use `git check-ignore -v <path>` to verify which rule excludes a local file.

## 6. Environment and deployment

There is no deployed service. Keep credentials out of repository content. GPU experiments use the local WSL2 environment when implementation begins.

## 7. Known pitfalls

A directory named `gitignore/` has no special meaning to Git. An exclusion rule in the root `.gitignore` covers its untracked contents.

`WebGPURenderer` uses TSL for custom materials on either backend. Three.js r186 `GaussianSplat` supports its `forceWebGL` fallback. Check background appearance and timing on each backend used for experiments. [r186 source](https://github.com/mrdoob/three.js/blob/r186/examples/jsm/objects/GaussianSplat.js#L78)

The upstream SO-101 tabletop XML requires the assembly in `env.py`, which attaches `robotstudio_so101` at `so101_mount` and carries over the arm's physics options. Preserve the upstream assembly and verify the exported asset in the browser. The upstream 30 Hz controller uses seven physics steps per action with default settings. Treat the Phase 001 2 ms browser timestep as its own baseline. Compare camera geometry and action units across runtimes and record both engine versions when reporting results. [Upstream assembly and timestep](https://huggingface.co/lerobot/so101-tabletop-mujoco/blob/e68145d8bd793c27fa2c13e31369a616895c5acb/env.py#L88)

MuJoCo stores runtime `mjData.qpos` hinge angles in radians regardless of `<compiler angle="degree"/>` in MJCF, while `lerobot/so101-tabletop-mujoco` uses degrees for the five arm joints and `0–100` for the gripper.

WebGL render-target pixel readbacks start from a bottom-left origin, while standard JPEG/PIL/PyTorch tensors and attention maps expect a top-left origin.
