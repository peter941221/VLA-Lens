import * as THREE from "three";
import { WebGPURenderer } from "three/webgpu";
import "./styles.css";
import { CONTROL_HZ, PHYSICS_DT, type WorkerMessage, type WorkerSnapshot, type WorkerRequest } from "./protocol";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("Application root is missing");

app.innerHTML = `
  <div class="shell">
    <header class="topbar"><div class="brand"><strong>VLA-LENS</strong><span>SO-101 replay workbench</span></div><div class="status"><i></i><span id="engine-status">loading physics worker</span></div></header>
    <main class="workspace">
      <section class="viewport"><div id="viewport"></div><div class="viewport-label">SCENE / SO-101 TABLETOP FIXTURE</div></section>
      <aside class="panel">
        <section><h1>Replay fixture</h1><p>Physics, camera snapshots, and pointer perturbation share one observation clock.</p><div class="button-row" style="margin-top:16px"><button class="primary" id="play" title="Pause simulation">Pause</button><button id="step" title="Advance one physics step">Step</button><button id="reset">Reset scene</button><button id="record">Export sample</button></div></section>
        <section><h2>Timeline</h2><div class="timeline"><div class="timeline-label"><span id="step-label">step 0</span><span id="time-label">0.000 s</span></div><input id="timeline" type="range" min="0" max="0" value="0" step="1" /></div><div class="readout"><div><dt>physics rate</dt><dd>${1 / PHYSICS_DT} Hz</dd></div><div><dt>control rate</dt><dd>${CONTROL_HZ} Hz</dd></div><div><dt>observations</dt><dd id="observation-label">0</dd></div><div><dt>session</dt><dd id="session-label">1</dd></div></div></section>
        <section><h2>Camera snapshots</h2><div class="camera-grid"><figure><canvas id="front-camera" width="640" height="480"></canvas><figcaption>front / 640 x 480</figcaption></figure><figure><canvas id="wrist-camera" width="640" height="480"></canvas><figcaption>wrist / 640 x 480</figcaption></figure></div></section>
        <section><h2>Event log</h2><div class="log" id="log"></div></section>
      </aside>
    </main>
    <footer class="footer"><span>Phase 001 · deterministic fixture</span><span id="backend-label">WebGPU renderer · WebGL2 backend</span></footer>
  </div>`;

const viewport = document.querySelector<HTMLDivElement>("#viewport")!;
const timeline = document.querySelector<HTMLInputElement>("#timeline")!;
const logElement = document.querySelector<HTMLDivElement>("#log")!;
const statusElement = document.querySelector<HTMLSpanElement>("#engine-status")!;
const stepLabel = document.querySelector<HTMLSpanElement>("#step-label")!;
const timeLabel = document.querySelector<HTMLSpanElement>("#time-label")!;
const observationLabel = document.querySelector<HTMLElement>("#observation-label")!;
const sessionLabel = document.querySelector<HTMLElement>("#session-label")!;

const worker = new Worker(new URL("./physics.worker.ts", import.meta.url), { type: "module" });
const send = (message: WorkerRequest) => worker.postMessage(message);
send({ type: "initialize", assetBaseUrl: new URL(import.meta.env.BASE_URL, document.baseURI).href });
const snapshots: WorkerSnapshot[] = [];
let latest: WorkerSnapshot | undefined;
let sessionId = 1;
let lastFrame = performance.now();
let dragActive = false;
let selectedSnapshot = 0;
let cameraCaptureChain = Promise.resolve();
let lastAutomaticCameraCapture = 0;
let isPlaying = true;
let renderer: WebGPURenderer;
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0c0e10");
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
camera.position.set(1.05, 0.95, 0.88);
camera.lookAt(0.02, 0.12, 0.12);
const objects = new Map<string, THREE.Object3D>();
const geometryObjects = new Map<number, THREE.Mesh>();
const meshGeometries = new Map<number, THREE.BufferGeometry>();
const AXIS_CONVERSION = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

function makeGeometry(shape: number, size: number[], meshId: number): THREE.BufferGeometry {
  if (shape === 2) return new THREE.SphereGeometry(size[0], 20, 14);
  if (shape === 3) return new THREE.CapsuleGeometry(size[0], size[1] * 2, 4, 12);
  if (shape === 5) return new THREE.CylinderGeometry(size[0], size[0], size[1] * 2, 20);
  if (shape === 7) return meshGeometries.get(meshId) ?? new THREE.BufferGeometry();
  return new THREE.BoxGeometry(size[0] * 2, size[2] * 2, size[1] * 2);
}

function updateGeometries(snapshot: WorkerSnapshot): void {
  for (const pose of snapshot.geomPoses) {
    if (!geometryObjects.has(pose.id)) {
      const material = new THREE.MeshStandardMaterial({ color: new THREE.Color(pose.rgba[0], pose.rgba[1], pose.rgba[2]), roughness: 0.75 });
      const mesh = new THREE.Mesh(makeGeometry(pose.type, pose.size, pose.meshId), material);
      mesh.name = `geom-${pose.id}`;
      scene.add(mesh);
      geometryObjects.set(pose.id, mesh);
    }
    const object = geometryObjects.get(pose.id)!;
    object.position.set(pose.position[0], pose.position[2], -pose.position[1]);
    const source = new THREE.Quaternion(pose.quaternion[1], pose.quaternion[2], pose.quaternion[3], pose.quaternion[0]);
    object.quaternion.copy(AXIS_CONVERSION).multiply(source).multiply(AXIS_CONVERSION.clone().invert());
  }
}

function addLog(message: string): void {
  const line = document.createElement("div");
  line.textContent = `${new Date().toLocaleTimeString([], { hour12: false })}  ${message}`;
  logElement.prepend(line);
  while (logElement.children.length > 8) logElement.lastElementChild?.remove();
}

function buildScene(): void {
  const ambient = new THREE.HemisphereLight("#d9e1dd", "#252a2b", 2.2);
  scene.add(ambient);
  const key = new THREE.DirectionalLight("#fff4df", 3.4);
  key.position.set(1.3, 2.2, 1.4);
  scene.add(key);
}

function updateScene(snapshot: WorkerSnapshot, forceCameraCapture = false): void {
  latest = snapshot;
  updateGeometries(snapshot);
  stepLabel.textContent = `step ${snapshot.physicsStep}`;
  timeLabel.textContent = `${snapshot.simTime.toFixed(3)} s`;
  timeline.max = String(Math.max(0, snapshots.length - 1));
  timeline.value = String(selectedSnapshot);
  observationLabel.textContent = String(snapshots.length);
  sessionLabel.textContent = String(snapshot.sessionId);
  const now = performance.now();
  if (forceCameraCapture || now - lastAutomaticCameraCapture >= 100) {
    lastAutomaticCameraCapture = now;
    void drawCameras(snapshot);
  }
}

function drawCameras(snapshot: WorkerSnapshot): Promise<void> {
  const capture = cameraCaptureChain.then(() => renderCameras(snapshot));
  cameraCaptureChain = capture.catch((error: unknown) => addLog(`camera readback: ${error instanceof Error ? error.message : String(error)}`));
  return capture;
}

async function renderCameras(snapshot: WorkerSnapshot): Promise<void> {
  try {
    updateGeometries(snapshot);
    for (const [cameraName, canvasId] of [["front", "front-camera"], ["wrist", "wrist-camera"]] as const) {
      const pose = snapshot.cameras[cameraName];
      if (!pose) continue;
      const cameraObject = new THREE.PerspectiveCamera(pose.fovy, pose.width / pose.height, 0.01, 10);
      cameraObject.position.set(pose.position[0], pose.position[2], -pose.position[1]);
      const rotation = pose.rotation;
      const matrix = new THREE.Matrix4().set(
        rotation[0], rotation[1], rotation[2], 0,
        rotation[3], rotation[4], rotation[5], 0,
        rotation[6], rotation[7], rotation[8], 0,
        0, 0, 0, 1,
      );
      const sourceRotation = new THREE.Quaternion().setFromRotationMatrix(matrix);
      cameraObject.quaternion.copy(AXIS_CONVERSION).multiply(sourceRotation).multiply(AXIS_CONVERSION.clone().invert());
      const target = new THREE.WebGLRenderTarget(pose.width, pose.height, { format: THREE.RGBAFormat, type: THREE.UnsignedByteType, depthBuffer: true });
      renderer.setRenderTarget(target);
      renderer.render(scene, cameraObject);
      const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, pose.width, pose.height) as Uint8Array;
      renderer.setRenderTarget(null);
      target.dispose();
      const canvas = document.querySelector<HTMLCanvasElement>(`#${canvasId}`)!;
      const context = canvas.getContext("2d")!;
      const image = context.createImageData(pose.width, pose.height);
      const rowSize = pose.width * 4;
      for (let row = 0; row < pose.height; row += 1) {
        const sourceStart = (pose.height - 1 - row) * rowSize;
        image.data.set(pixels.subarray(sourceStart, sourceStart + rowSize), row * rowSize);
      }
      context.putImageData(image, 0, 0);
    }
  } finally { if (latest) updateGeometries(latest); }
}

function render(): void { renderer.render(scene, camera); requestAnimationFrame(render); }

async function start(): Promise<void> {
  buildScene();
  renderer = new WebGPURenderer({ antialias: true });
  await renderer.init();
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  viewport.appendChild(renderer.domElement);
  resize();
  window.addEventListener("resize", resize);
  requestAnimationFrame(render);
  send({ type: "reset", sessionId });
}

function resize(): void { const width = viewport.clientWidth; const height = viewport.clientHeight; camera.aspect = width / Math.max(height, 1); camera.updateProjectionMatrix(); renderer?.setSize(width, height, false); }

function frame(now: number): void {
  const elapsed = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  if (isPlaying && document.visibilityState === "visible") send({ type: "step", elapsedSeconds: elapsed });
  requestAnimationFrame(frame);
}

worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
  const message = event.data;
  if (message.type === "ready") {
    for (const mesh of message.meshes) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
      geometry.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
      geometry.computeVertexNormals();
      meshGeometries.set(mesh.id, geometry);
    }
    statusElement.textContent = "worker ready";
    addLog(message.model);
  }
  if (message.type === "snapshot") { snapshots.push(message); if (snapshots.length > 500) snapshots.shift(); updateScene(message); }
  if (message.type === "error") { statusElement.textContent = "worker error"; addLog(message.message); }
  if (message.type === "warning") addLog(message.message);
};
worker.onerror = (event) => { statusElement.textContent = "worker load error"; addLog(`worker: ${event.message}`); };

document.querySelector<HTMLButtonElement>("#play")!.addEventListener("click", (event) => { isPlaying = !isPlaying; const button = event.currentTarget as HTMLButtonElement; button.textContent = isPlaying ? "Pause" : "Play"; button.title = isPlaying ? "Pause simulation" : "Resume simulation"; lastFrame = performance.now(); });
document.querySelector<HTMLButtonElement>("#step")!.addEventListener("click", () => { isPlaying = false; document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play"; send({ type: "advance", steps: 1 }); });
document.querySelector<HTMLButtonElement>("#reset")!.addEventListener("click", () => { sessionId += 1; snapshots.length = 0; selectedSnapshot = 0; latest = undefined; isPlaying = true; document.querySelector<HTMLButtonElement>("#play")!.textContent = "Pause"; send({ type: "reset", sessionId }); addLog(`reset session ${sessionId}`); });
document.querySelector<HTMLButtonElement>("#record")!.addEventListener("click", async () => {
  if (!latest) return;
  const captured = latest;
  await drawCameras(captured);
  const front = document.querySelector<HTMLCanvasElement>("#front-camera")!.toDataURL("image/jpeg", 0.92);
  const wrist = document.querySelector<HTMLCanvasElement>("#wrist-camera")!.toDataURL("image/jpeg", 0.92);
  const episode = {
    schemaVersion: 1,
    episodeId: `fixture-${captured.sessionId}-${captured.physicsStep}`,
    source: { model: "SO-101 tabletop fixture", engine: "MuJoCo WASM 4.1.0", physicsTimestepSeconds: PHYSICS_DT },
    coordinateConvention: "mujoco-z-up / three-y-up",
    actionConvention: { order: ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], armUnits: "radians in fixture qpos", gripperUnits: "radians in fixture qpos" },
    observations: snapshots.map((snapshot) => ({ obsId: `${snapshot.sessionId}-${snapshot.physicsStep}`, sessionId: snapshot.sessionId, physicsStep: snapshot.physicsStep, simTime: snapshot.simTime, qpos: snapshot.qpos, bodies: snapshot.bodies, geomPoses: snapshot.geomPoses, cameras: snapshot.cameras, images: snapshot.physicsStep === captured.physicsStep ? { front, wrist } : undefined })),
  };
  const blob = new Blob([JSON.stringify(episode)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${episode.episodeId}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
  addLog(`exported ${episode.observations.length} observations with front + wrist images`);
});
timeline.addEventListener("input", () => { selectedSnapshot = Number(timeline.value); const snapshot = snapshots[selectedSnapshot]; if (snapshot) updateScene(snapshot, true); });

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
viewport.addEventListener("pointerdown", (event) => { pointer.set((event.offsetX / viewport.clientWidth) * 2 - 1, -(event.offsetY / viewport.clientHeight) * 2 + 1); raycaster.setFromCamera(pointer, camera); const hit = raycaster.intersectObject(objects.get("red_cube")!, true)[0]; if (hit) { dragActive = true; viewport.setPointerCapture(event.pointerId); addLog("drag started: red_cube"); } });
viewport.addEventListener("pointermove", (event) => { if (!dragActive) return; const x = (event.offsetX / viewport.clientWidth - 0.5) * 0.8; const y = (0.5 - event.offsetY / viewport.clientHeight) * 0.6; send({ type: "drag", target: [x, y, 0.035] }); });
viewport.addEventListener("pointerup", (event) => { if (!dragActive) return; dragActive = false; viewport.releasePointerCapture(event.pointerId); send({ type: "drag", target: null }); addLog("drag released"); });

void start().then(() => requestAnimationFrame(frame)).catch((error: unknown) => { statusElement.textContent = "renderer error"; addLog(error instanceof Error ? error.message : String(error)); });
