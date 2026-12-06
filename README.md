# VLA-Lens

VLA-Lens is a browser workbench for inspecting vision-language-action policies in robot simulation. The live fixture uses the SO-100 arm from MuJoCo Menagerie, a MuJoCo WebAssembly worker, a Three.js viewport, two camera snapshots, action-chunk timing tests, and JSON episode export.

## Run

```powershell
npm install
npm run dev
```

Run `npm run validate:so100` to compile the bundled scene with MuJoCo WASM and check all six joint controls. Rebuild the assembled scene with `python scripts/build_so100_scene.py` after changing the source scene or robot model; that command requires Python MuJoCo 3.3.7.

The SO-100 model and meshes are from `google-deepmind/mujoco_menagerie/trs_so_arm100` and are retained under `public/assets/so100/` with the upstream Apache-2.0 notice. `scripts/build_so100_scene.py` assembles the tabletop scene and moving wrist camera around the upstream robot model. The browser worker uses `@mujoco/mujoco` 4.1.0 and loads the WASM runtime from `public/assets/wasm/`.

`npm run check` runs TypeScript checks. `npm run build` creates a static production bundle.

Use `Load replay` in the workbench to open a JSON package exported by `Export sample`. The replay loader checks schema version, increasing physics steps, both camera records, and pose arrays before replacing the live timeline.

`Play` advances the 2 ms MuJoCo physics clock. `Start timing test` applies synthetic six-joint action chunks to validate the control and visualization path; it does not consume the task text or perform pick-and-place. `Step` advances one physics step, `Reset scene` restores the initial pose, and the timeline controls recorded observations after a replay package is loaded. The front and wrist camera views use a 640 x 480 image; the wrist camera is attached to the SO-100 gripper. Task manipulation requires a fine-tuned SO-100 SmolVLA checkpoint and camera images that pass readback validation.

The local technical design and development plan is kept outside the public source tree; the public implementation exposes the validated replay contract through `src/replay.ts` and the Phase 002 tests.

Phase 003 adds a deterministic policy stub, a 30 Hz action-chunk queue, delayed-action application logging, and `Preview future`. The preview rolls each action chunk forward in an isolated MuJoCo state and draws three predicted robot poses. This validates the control and latency path; it is not a trained SmolVLA policy. The task text field is reserved for the future SmolVLA bridge and is intentionally not consumed by the stub.

SmolVLA requires a Python LeRobot environment and a task-specific fine-tuned checkpoint. The browser-to-bridge contract follows the SO-100 six-joint order and top/wrist camera inputs. The base model remains diagnostic-only; control stays disabled until a task checkpoint is provided and verified. The official setup and fine-tuning guidance are at https://huggingface.co/docs/lerobot/smolvla

The local bridge is `scripts/smolvla_bridge.py`. Run it in the WSL2 SmolVLA environment with `HF_HOME` pointing to a writable cache, then use `Start SmolVLA` in the browser. The bridge binds to `127.0.0.1:8765`, accepts the two 640 x 480 camera data URLs, six policy-boundary values, and the task instruction, then returns a postprocessed action chunk. `lerobot/smolvla_base` is only a runtime smoke test until it is fine-tuned on the SO-100 pick-place data or a task-matched checkpoint.
