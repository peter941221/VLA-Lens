# VLA-Lens

VLA-Lens is a browser workbench for inspecting vision-language-action policies in robot simulation. The first milestone is a SO-101 tabletop fixture with a MuJoCo WebAssembly worker, a Three.js viewport, two camera snapshots, pointer perturbation, and JSON episode export.

## Run

```powershell
npm install
npm run dev
```

The implementation currently uses the pinned upstream SO-101 scene assets in `public/assets/so101/`. `scripts/build_so101_scene.py` reproduces the assembled MJCF with MuJoCo 3.3.7. The browser worker uses `@mujoco/mujoco` 4.1.0 and loads the WASM runtime from `public/assets/wasm/`.

`npm run check` runs TypeScript checks. `npm run build` creates a static production bundle.

Use `Load replay` in the workbench to open a JSON package exported by `Export sample`. The replay loader checks schema version, increasing physics steps, both camera records, and pose arrays before replacing the live timeline.

The local technical design and development plan is kept outside the public source tree; the public implementation exposes the validated replay contract through `src/replay.ts` and the Phase 002 tests.
