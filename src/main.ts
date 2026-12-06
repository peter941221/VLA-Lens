import * as THREE from "three";
import { MeshStandardNodeMaterial, WebGPURenderer } from "three/webgpu";
import { color, mix, positionWorld, select, texture, uniform, vec4 } from "three/tsl";
import "./styles.css";
import { CONTROL_HZ, PHYSICS_DT, type WorkerMessage, type WorkerSnapshot, type WorkerRequest } from "./protocol";
import { computeDeterministicAction } from "./policy";
import { projectMujocoPoint } from "./projection";
import { validateReplayEpisode, type ReplayObservation } from "./replay";
import { hasVisibleCameraContent } from "./camera";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("Application root is missing");

app.innerHTML = `
  <div class="shell">
    <header class="topbar"><div class="brand"><strong>VLA-LENS</strong><span>SO-100 replay workbench</span></div><div class="status"><i></i><span id="engine-status">loading physics worker</span></div></header>
    <main class="workspace">
      <section class="viewport"><div id="viewport"></div><div class="viewport-label">SCENE / SO-100 TABLETOP</div></section>
      <aside class="panel">
        <section><h1>Replay fixture</h1><p>Run a local policy to move the arm. Drag the red cube to perturb the scene.</p><div class="button-row" style="margin-top:16px"><button class="primary" id="play" title="Pause simulation">Pause</button><button id="step" title="Advance one physics step">Step</button><button id="policy-toggle">Start demo policy</button><button id="smolvla-toggle">Start SmolVLA</button><button id="policy-preview">Preview future</button><button id="reset">Reset scene</button><button id="record">Export sample</button><button id="load-replay">Load replay</button><input id="replay-file" type="file" accept="application/json" hidden /></div><label class="task-control">Task <input id="task-instruction" value="Pick up the red cube and place it in the green box." /></label><p id="policy-status" style="margin-top:10px">policy: off · local SmolVLA bridge not checked</p></section>
        <section><h2>Timeline</h2><div class="timeline"><div class="timeline-label"><span id="step-label">step 0</span><span id="time-label">0.000 s</span></div><input id="timeline" type="range" min="0" max="0" value="0" step="1" /></div><div class="readout"><div><dt>physics rate</dt><dd>${1 / PHYSICS_DT} Hz</dd></div><div><dt>control rate</dt><dd>${CONTROL_HZ} Hz</dd></div><div><dt>observations</dt><dd id="observation-label">0</dd></div><div><dt>session</dt><dd id="session-label">1</dd></div></div></section>
        <section><h2>Camera snapshots</h2><div class="camera-grid"><figure><canvas id="front-camera" width="640" height="480"></canvas><figcaption>front / 640 x 480</figcaption></figure><figure><canvas id="wrist-camera" width="640" height="480"></canvas><figcaption>wrist / 640 x 480</figcaption></figure></div><div class="signal-controls"><label><input id="signal-toggle" type="checkbox" checked /> Project calibration signal</label><select id="signal-camera" aria-label="Signal camera"><option value="front">front</option><option value="wrist">wrist</option></select><label><input id="ghost-toggle" type="checkbox" /> Next recorded pose</label><label><input id="policy-ghost-toggle" type="checkbox" checked /> Predicted policy path</label></div><p id="signal-label" style="margin-top:10px">signal: synthetic spatial calibration</p><p id="forecast-label" style="margin-top:6px">forecast: none</p></section>
        <section><h2>Event log</h2><div class="log" id="log"></div></section>
      </aside>
    </main>
    <footer class="footer"><span>Phase 002 · recorded observation replay</span><span id="backend-label">WebGPU renderer · WebGL2 backend</span></footer>
  </div>`;

const viewport = document.querySelector<HTMLDivElement>("#viewport")!;
const timeline = document.querySelector<HTMLInputElement>("#timeline")!;
const logElement = document.querySelector<HTMLDivElement>("#log")!;
const statusElement = document.querySelector<HTMLSpanElement>("#engine-status")!;
const stepLabel = document.querySelector<HTMLSpanElement>("#step-label")!;
const timeLabel = document.querySelector<HTMLSpanElement>("#time-label")!;
const observationLabel = document.querySelector<HTMLElement>("#observation-label")!;
const sessionLabel = document.querySelector<HTMLElement>("#session-label")!;
const signalLabel = document.querySelector<HTMLElement>("#signal-label")!;
const replayFile = document.querySelector<HTMLInputElement>("#replay-file")!;
const signalToggle = document.querySelector<HTMLInputElement>("#signal-toggle")!;
const signalCamera = document.querySelector<HTMLSelectElement>("#signal-camera")!;
const ghostToggle = document.querySelector<HTMLInputElement>("#ghost-toggle")!;
const policyGhostToggle = document.querySelector<HTMLInputElement>("#policy-ghost-toggle")!;
const policyStatus = document.querySelector<HTMLElement>("#policy-status")!;
const forecastLabel = document.querySelector<HTMLElement>("#forecast-label")!;
const taskInstruction = document.querySelector<HTMLInputElement>("#task-instruction")!;
const smolVlaToggle = document.querySelector<HTMLButtonElement>("#smolvla-toggle")!;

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
let replayMode = false;
let replayClock = 0;
let replayPreviousIndex = -1;
let isPolicyEnabled = false;
let isSmolVlaEnabled = false;
let smolVlaInFlight = false;
let lastPolicyChunkStart = -1;
let policyForecast: WorkerSnapshot[] = [];
let renderer: WebGPURenderer;
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0c0e10");
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
camera.position.set(1.05, 0.95, 0.88);
camera.lookAt(0.02, 0.12, 0.12);
const objects = new Map<string, THREE.Object3D>();
const geometryObjects = new Map<number, THREE.Mesh>();
const meshGeometries = new Map<number, THREE.BufferGeometry>();
const ghostGeometries = new Map<number, THREE.Mesh>();
const policyGhostGeometries = new Map<string, THREE.Mesh>();
const cameraImageHistory = new Map<string, { front: string; wrist: string }>();
const robotBodyNames = new Set(["Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"]);
const AXIS_CONVERSION = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
const cameraTargets = new Map<"front" | "wrist", THREE.WebGLRenderTarget>();
const projectViewProjection = uniform(new THREE.Matrix4());
const projectViewMatrix = uniform(new THREE.Matrix4());
const signalEnabled = uniform(1);
const depthNear = uniform(0.01);
const depthFar = uniform(10);
const depthToWindowScale = uniform(1);
const depthToWindowBias = uniform(0);
const depthTolerance = uniform(0.002);
const projectedDepthTexture = texture(new THREE.DepthTexture(640, 480, THREE.UnsignedIntType));
const signalTexture = texture(new THREE.DataTexture(new Uint8Array(4), 1, 1, THREE.RGBAFormat));
let currentSignalData: THREE.DataTexture | undefined;

function makeDemoActionChunk(snapshot: WorkerSnapshot, firstActionTick: number): number[][] {
  return Array.from({ length: 6 }, (_, index) => computeDeterministicAction(snapshot, firstActionTick + index));
}

function snapshotToPolicyState(snapshot: WorkerSnapshot): number[] {
  const degrees = (name: string): number => (snapshot.joints[name] ?? 0) * 180 / Math.PI;
  return [degrees("Rotation"), degrees("Pitch"), degrees("Elbow"), degrees("Wrist_Pitch"), degrees("Wrist_Roll"), degrees("Jaw")];
}

async function requestSmolVlaChunk(snapshot: WorkerSnapshot, firstActionTick: number): Promise<void> {
  if (smolVlaInFlight) return;
  const exactImageKey = `${snapshot.sessionId}-${snapshot.physicsStep}`;
  const cameraImages = cameraImageHistory.get(exactImageKey) ?? [...cameraImageHistory.entries()]
    .filter(([key]) => key.startsWith(`${snapshot.sessionId}-`))
    .at(-1)?.[1];
  if (!cameraImages) {
    policyStatus.textContent = "policy: waiting for valid front and wrist camera frames";
    return;
  }
  smolVlaInFlight = true;
  try {
    const response = await fetch("http://127.0.0.1:8765/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ state: snapshotToPolicyState(snapshot), front: cameraImages.front, wrist: cameraImages.wrist, task: taskInstruction.value, applyTick: firstActionTick }) });
    const result = await response.json() as { actions?: number[][]; source?: string; latencyMs?: number; error?: string; firstActionTick?: number; controlEnabled?: boolean };
    if (!response.ok || !result.actions?.length) throw new Error(result.error ?? `bridge returned ${response.status}`);
    if (!result.controlEnabled) throw new Error("checkpoint is diagnostic-only; fine-tune a task checkpoint before control");
    const appliedTick = Number.isInteger(result.firstActionTick) ? result.firstActionTick! : firstActionTick;
    send({ type: "apply-action", chunk: { firstActionTick: appliedTick, strideTicks: 1, actions: result.actions } });
    send({ type: "preview-actions", actions: result.actions.slice(0, 12), firstActionTick: appliedTick, stepsPerAction: Math.round(500 / CONTROL_HZ) });
    policyStatus.textContent = `policy: ${result.source ?? "SmolVLA"} · ${result.latencyMs ?? "?"} ms`; addLog(`SmolVLA action chunk received: ${result.actions.length} actions`);
  } catch (error) {
    policyStatus.textContent = `policy: SmolVLA bridge error · ${error instanceof Error ? error.message : String(error)}`;
    addLog(`SmolVLA bridge: ${error instanceof Error ? error.message : String(error)}`);
    isSmolVlaEnabled = false; smolVlaToggle.textContent = "Start SmolVLA";
  } finally { smolVlaInFlight = false; }
}

function makeGeometry(shape: number, size: number[], meshId: number): THREE.BufferGeometry {
  let geometry: THREE.BufferGeometry;
  if (shape === 2) geometry = new THREE.SphereGeometry(size[0], 20, 14);
  else if (shape === 3) geometry = new THREE.CapsuleGeometry(size[0], size[1] * 2, 4, 12);
  else if (shape === 5) geometry = new THREE.CylinderGeometry(size[0], size[0], size[1] * 2, 20);
  else if (shape === 7) geometry = meshGeometries.get(meshId)?.clone() ?? new THREE.BufferGeometry();
  else geometry = new THREE.BoxGeometry(size[0] * 2, size[2] * 2, size[1] * 2);
  return geometry;
}

function updateGeometries(snapshot: WorkerSnapshot): void {
  for (const pose of snapshot.geomPoses) {
    if (!geometryObjects.has(pose.id)) {
      const baseColor = new THREE.Color(pose.rgba[0], pose.rgba[1], pose.rgba[2]);
      const material = createProjectiveMaterial(baseColor);
      const mesh = new THREE.Mesh(makeGeometry(pose.type, pose.size, pose.meshId), material);
      mesh.name = `geom-${pose.id}`;
      scene.add(mesh);
      if (pose.bodyName === "red_cube" && !objects.has("red_cube")) objects.set("red_cube", mesh);
      geometryObjects.set(pose.id, mesh);
    }
    const object = geometryObjects.get(pose.id)!;
    object.position.set(pose.position[0], pose.position[2], -pose.position[1]);
    const source = new THREE.Quaternion(pose.quaternion[1], pose.quaternion[2], pose.quaternion[3], pose.quaternion[0]);
    object.quaternion.copy(AXIS_CONVERSION).multiply(source).multiply(AXIS_CONVERSION.clone().invert());
  }
}

function updateGhost(snapshot: WorkerSnapshot): void {
  const future = snapshots[Math.min(selectedSnapshot + 4, snapshots.length - 1)];
  if (!ghostToggle.checked || !future || future === snapshot) {
    for (const ghost of ghostGeometries.values()) ghost.visible = false;
    return;
  }
  const futureGeometry = new Map(future.geomPoses.map((pose) => [pose.id, pose]));
  for (const pose of snapshot.geomPoses) {
    if (!robotBodyNames.has(pose.bodyName)) continue;
    const futurePose = futureGeometry.get(pose.id);
    if (!futurePose) continue;
    let ghost = ghostGeometries.get(pose.id);
    if (!ghost) {
      const source = geometryObjects.get(pose.id);
      if (!source) continue;
      ghost = new THREE.Mesh(source.geometry, new THREE.MeshBasicMaterial({ color: "#57c6b2", wireframe: true, transparent: true, opacity: 0.55, depthWrite: false }));
      ghost.renderOrder = 2;
      scene.add(ghost);
      ghostGeometries.set(pose.id, ghost);
    }
    ghost.visible = true;
    ghost.position.set(futurePose.position[0], futurePose.position[2], -futurePose.position[1]);
    const source = new THREE.Quaternion(futurePose.quaternion[1], futurePose.quaternion[2], futurePose.quaternion[3], futurePose.quaternion[0]);
    ghost.quaternion.copy(AXIS_CONVERSION).multiply(source).multiply(AXIS_CONVERSION.clone().invert());
  }
}

function updatePolicyGhosts(): void {
  const activeKeys = new Set<string>();
  if (policyGhostToggle.checked && policyForecast.length > 0) {
    const forecastFrames = [...new Set([0, Math.floor((policyForecast.length - 1) / 2), policyForecast.length - 1])];
    forecastFrames.forEach((frameIndex, displayIndex) => {
      const future = policyForecast[frameIndex];
      for (const pose of future.geomPoses) {
        if (!robotBodyNames.has(pose.bodyName)) continue;
        const key = `${frameIndex}-${pose.id}`;
        activeKeys.add(key);
        let ghost = policyGhostGeometries.get(key);
        if (!ghost) {
          const source = geometryObjects.get(pose.id);
          if (!source) continue;
          ghost = new THREE.Mesh(source.geometry, new THREE.MeshBasicMaterial({
            color: ["#58c5b2", "#e5bd54", "#ef8267"][displayIndex], wireframe: true, transparent: true,
            opacity: [0.28, 0.42, 0.62][displayIndex], depthWrite: false,
          }));
          ghost.renderOrder = 2;
          scene.add(ghost);
          policyGhostGeometries.set(key, ghost);
        }
        ghost.visible = true;
        ghost.position.set(pose.position[0], pose.position[2], -pose.position[1]);
        const source = new THREE.Quaternion(pose.quaternion[1], pose.quaternion[2], pose.quaternion[3], pose.quaternion[0]);
        ghost.quaternion.copy(AXIS_CONVERSION).multiply(source).multiply(AXIS_CONVERSION.clone().invert());
      }
    });
  }
  for (const [key, ghost] of policyGhostGeometries) if (!activeKeys.has(key)) ghost.visible = false;
}

function createProjectiveMaterial(baseColor: THREE.Color): MeshStandardNodeMaterial {
  const material = new MeshStandardNodeMaterial({ color: baseColor, roughness: 0.75 });
  const clipPosition = projectViewProjection.mul(vec4(positionWorld, 1));
  const safeW = clipPosition.w.max(0.000001);
  const projectedUv = clipPosition.xy.div(safeW).mul(0.5).add(0.5);
  const windowDepth = clipPosition.z.div(safeW).mul(depthToWindowScale).add(depthToWindowBias);
  const occluderDepth = texture(projectedDepthTexture, projectedUv).r;
  const surfaceViewDepth = projectViewMatrix.mul(vec4(positionWorld, 1)).z.negate();
  const occluderMeters = depthNear.mul(depthFar).div(depthFar.sub(occluderDepth.mul(depthFar.sub(depthNear))));
  const attention = texture(signalTexture, projectedUv).r;
  const insideImage = projectedUv.x.greaterThanEqual(0).and(projectedUv.x.lessThanEqual(1)).and(projectedUv.y.greaterThanEqual(0)).and(projectedUv.y.lessThanEqual(1));
  const insideClip = clipPosition.w.greaterThan(0).and(windowDepth.greaterThanEqual(0)).and(windowDepth.lessThanEqual(1));
  const visible = surfaceViewDepth.lessThanEqual(occluderMeters.add(depthTolerance));
  const strength = select(insideImage.and(insideClip).and(visible), attention.mul(signalEnabled), 0).clamp(0, 1);
  const heatColor = mix(color("#0b9a82"), color("#ffbd43"), attention);
  material.colorNode = mix(color(baseColor), heatColor, strength.mul(0.9));
  return material;
}

function makeCameraTarget(): THREE.WebGLRenderTarget {
  const target = new THREE.WebGLRenderTarget(640, 480, { format: THREE.RGBAFormat, type: THREE.UnsignedByteType, depthBuffer: true });
  target.depthTexture = new THREE.DepthTexture(640, 480, THREE.UnsignedIntType);
  return target;
}

function buildCalibrationSignal(snapshot: WorkerSnapshot, cameraName: "front" | "wrist"): void {
  const pose = snapshot.cameras[cameraName];
  const cube = snapshot.bodies.red_cube;
  if (!pose || !cube) return;
  const projected = projectMujocoPoint(cube.position, pose.position, pose.rotation, pose.width, pose.height, pose.fovy);
  if (!projected.visible) return;
  const width = 64;
  const height = 48;
  const bytes = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row += 1) {
    const v = row / (height - 1);
    for (let column = 0; column < width; column += 1) {
      const u = column / (width - 1);
      const radius = ((u - projected.u) ** 2 + (v - (1 - projected.v)) ** 2) / 0.002;
      const value = Math.round(255 * Math.exp(-radius));
      const offset = (row * width + column) * 4;
      bytes[offset] = value;
      bytes[offset + 1] = value;
      bytes[offset + 2] = value;
      bytes[offset + 3] = 255;
    }
  }
  currentSignalData?.dispose();
  currentSignalData = new THREE.DataTexture(bytes, width, height, THREE.RGBAFormat);
  currentSignalData.magFilter = THREE.LinearFilter;
  currentSignalData.minFilter = THREE.LinearFilter;
  currentSignalData.generateMipmaps = false;
  currentSignalData.needsUpdate = true;
  signalTexture.value = currentSignalData;
}

function setProjectiveSignal(snapshot: WorkerSnapshot, cameraName: "front" | "wrist"): void {
  const cameraObject = cameraFromSnapshot(snapshot, cameraName);
  cameraObject.updateMatrixWorld(true);
  projectViewMatrix.value.copy(cameraObject.matrixWorldInverse);
  projectViewProjection.value.multiplyMatrices(cameraObject.projectionMatrix, cameraObject.matrixWorldInverse);
  depthNear.value = cameraObject.near;
  depthFar.value = cameraObject.far;
  const backend = renderer.backend as typeof renderer.backend & { isWebGLBackend?: boolean };
  depthToWindowScale.value = backend.isWebGLBackend ? 0.5 : 1;
  depthToWindowBias.value = backend.isWebGLBackend ? 0.5 : 0;
  projectedDepthTexture.value = cameraTargets.get(cameraName)!.depthTexture!;
  signalEnabled.value = signalToggle.checked ? 1 : 0;
  buildCalibrationSignal(snapshot, cameraName);
}

function cameraFromSnapshot(snapshot: WorkerSnapshot, name: "front" | "wrist"): THREE.PerspectiveCamera {
  const pose = snapshot.cameras[name];
  const cameraObject = new THREE.PerspectiveCamera(pose.fovy, pose.width / pose.height, 0.01, 10);
  cameraObject.position.set(pose.position[0], pose.position[2], -pose.position[1]);
  const rotation = pose.rotation;
  const matrix = new THREE.Matrix4().set(rotation[0], rotation[1], rotation[2], 0, rotation[3], rotation[4], rotation[5], 0, rotation[6], rotation[7], rotation[8], 0, 0, 0, 0, 1);
  const sourceRotation = new THREE.Quaternion().setFromRotationMatrix(matrix);
  cameraObject.quaternion.copy(AXIS_CONVERSION).multiply(sourceRotation).multiply(AXIS_CONVERSION.clone().invert());
  cameraObject.updateMatrixWorld(true);
  return cameraObject;
}

function addLog(message: string): void {
  const line = document.createElement("div");
  line.textContent = `${new Date().toLocaleTimeString([], { hour12: false })}  ${message}`;
  logElement.prepend(line);
  while (logElement.children.length > 8) logElement.lastElementChild?.remove();
}

function buildScene(): void {
  const ambient = new THREE.HemisphereLight("#d9e1dd", "#252a2b", 0.85);
  scene.add(ambient);
  const key = new THREE.DirectionalLight("#fff4df", 1.25);
  key.position.set(1.3, 2.2, 1.4);
  scene.add(key);
}

function updateScene(snapshot: WorkerSnapshot, forceCameraCapture = false): void {
  latest = snapshot;
  updateGeometries(snapshot);
  updateGhost(snapshot);
  updatePolicyGhosts();
  setProjectiveSignal(snapshot, signalCamera.value as "front" | "wrist");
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

function drawCameraDiagnostic(canvas: HTMLCanvasElement, cameraName: "front" | "wrist", snapshot: WorkerSnapshot): void {
  const context = canvas.getContext("2d")!;
  context.fillStyle = "#101517";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = "#315a53";
  context.strokeRect(28, 28, canvas.width - 56, canvas.height - 56);
  context.fillStyle = "#9ab8ae";
  context.font = "16px monospace";
  context.fillText(`${cameraName} / obs ${snapshot.physicsStep}`, 40, 52);
  context.fillStyle = "#e2a46f";
  context.fillText("camera readback unavailable", 40, 78);
  context.fillStyle = "#636e67";
  context.fillRect(130, 315, 380, 18);
  context.fillStyle = cameraName === "front" ? "#d44d3c" : "#4fb477";
  context.fillRect(cameraName === "front" ? 355 : 280, 280, 42, 42);
  context.fillStyle = "#57c6b2";
  context.fillRect(80, 160, 22, 155);
}

async function renderCameras(snapshot: WorkerSnapshot): Promise<void> {
  try {
    updateGeometries(snapshot);
    signalEnabled.value = 0;
    let hasRealCameraImages = true;
    for (const [cameraName, canvasId] of [["front", "front-camera"], ["wrist", "wrist-camera"]] as const) {
      const replayImages = (snapshot as ReplayObservation).images;
      if (replayImages) {
        const image = new Image();
        image.src = replayImages[cameraName];
        await image.decode();
        document.querySelector<HTMLCanvasElement>(`#${canvasId}`)!.getContext("2d")!.drawImage(image, 0, 0, 640, 480);
        continue;
      }
      const pose = snapshot.cameras[cameraName];
      if (!pose) continue;
      const cameraObject = cameraFromSnapshot(snapshot, cameraName);
      const target = cameraTargets.get(cameraName)!;
      const nonAttachedCamera = cameraName === "front" ? "wrist" : "front";
      projectedDepthTexture.value = cameraTargets.get(nonAttachedCamera)!.depthTexture!;
      renderer.setRenderTarget(target);
      renderer.render(scene, cameraObject);
      renderer.setRenderTarget(null);
      const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, pose.width, pose.height) as Uint8Array;
      const canvas = document.querySelector<HTMLCanvasElement>(`#${canvasId}`)!;
      if (!hasVisibleCameraContent(pixels)) {
        drawCameraDiagnostic(canvas, cameraName, snapshot);
        hasRealCameraImages = false;
        continue;
      }
      const context = canvas.getContext("2d")!;
      const image = context.createImageData(pose.width, pose.height);
      const rowSize = pose.width * 4;
      for (let row = 0; row < pose.height; row += 1) {
        const sourceStart = (pose.height - 1 - row) * rowSize;
        image.data.set(pixels.subarray(sourceStart, sourceStart + rowSize), row * rowSize);
      }
      context.putImageData(image, 0, 0);
    }
    const imageKey = `${snapshot.sessionId}-${snapshot.physicsStep}`;
    if (hasRealCameraImages && !(snapshot as ReplayObservation).images) {
      cameraImageHistory.set(imageKey, {
        front: document.querySelector<HTMLCanvasElement>("#front-camera")!.toDataURL("image/jpeg", 0.92),
        wrist: document.querySelector<HTMLCanvasElement>("#wrist-camera")!.toDataURL("image/jpeg", 0.92),
      });
    } else if (!hasRealCameraImages) cameraImageHistory.delete(imageKey);
    if (cameraImageHistory.size > 32) cameraImageHistory.delete(cameraImageHistory.keys().next().value!);
  } finally {
    if (latest) {
      updateGeometries(latest);
      setProjectiveSignal(latest, signalCamera.value as "front" | "wrist");
    }
  }
}

function render(): void { renderer.render(scene, camera); requestAnimationFrame(render); }

async function start(): Promise<void> {
  buildScene();
  renderer = new WebGPURenderer({ antialias: true });
  await renderer.init();
  cameraTargets.set("front", makeCameraTarget());
  cameraTargets.set("wrist", makeCameraTarget());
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
  if (replayMode && isPlaying && snapshots.length > 0) {
    replayClock += elapsed;
    const targetTime = snapshots[0].simTime + replayClock;
    while (selectedSnapshot + 1 < snapshots.length && snapshots[selectedSnapshot + 1].simTime <= targetTime) selectedSnapshot += 1;
    if (selectedSnapshot !== replayPreviousIndex) {
      replayPreviousIndex = selectedSnapshot;
      timeline.value = String(selectedSnapshot);
      updateScene(snapshots[selectedSnapshot], true);
    }
    if (selectedSnapshot === snapshots.length - 1 && targetTime >= snapshots[selectedSnapshot].simTime) {
      isPlaying = false;
      document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
    }
  } else if (isPlaying && !replayMode && document.visibilityState === "visible") {
    send({ type: "step", elapsedSeconds: elapsed });
    if (isSmolVlaEnabled && latest) {
      const controlTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ));
      if (controlTick > lastPolicyChunkStart) { lastPolicyChunkStart = controlTick; void requestSmolVlaChunk(latest, controlTick + 1); }
    } else if (isPolicyEnabled && latest) {
      const controlTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ));
      const firstActionTick = controlTick + 1;
      if (firstActionTick > lastPolicyChunkStart) {
        lastPolicyChunkStart = firstActionTick;
        const actions = makeDemoActionChunk(latest, firstActionTick);
        send({ type: "apply-action", chunk: { firstActionTick, strideTicks: 1, actions } });
      }
    }
  }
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
  if (message.type === "snapshot" && !replayMode) { snapshots.push(message); if (snapshots.length > 500) snapshots.shift(); updateScene(message); }
  if (message.type === "policy-preview") {
    policyForecast = message.snapshots;
    forecastLabel.textContent = `forecast: ${message.snapshots.length} predicted observations from ${message.source}`;
    updatePolicyGhosts();
    addLog(`policy preview: ${message.snapshots.length} future observations`);
  }
  if (message.type === "control-applied") addLog(`action ${message.actionIndex + 1} applied: requested tick ${message.requestedTick}, actual tick ${message.appliedTick}`);
  if (message.type === "error") { statusElement.textContent = "worker error"; addLog(message.message); }
  if (message.type === "warning") addLog(message.message);
};
worker.onerror = (event) => { statusElement.textContent = "worker load error"; addLog(`worker: ${event.message}`); };

document.querySelector<HTMLButtonElement>("#play")!.addEventListener("click", (event) => {
  isPlaying = !isPlaying;
  const button = event.currentTarget as HTMLButtonElement;
  if (replayMode && isPlaying && selectedSnapshot === snapshots.length - 1) {
    selectedSnapshot = 0;
    replayPreviousIndex = -1;
    updateScene(snapshots[0], true);
  }
  button.textContent = isPlaying ? "Pause" : "Play";
  button.title = isPlaying ? "Pause simulation" : "Resume simulation";
  if (replayMode && isPlaying) replayClock = snapshots[selectedSnapshot].simTime - snapshots[0].simTime;
  lastFrame = performance.now();
});
document.querySelector<HTMLButtonElement>("#step")!.addEventListener("click", () => {
  isPlaying = false;
  document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
  if (replayMode) {
    selectedSnapshot = Math.min(selectedSnapshot + 1, snapshots.length - 1);
    replayClock = snapshots[selectedSnapshot].simTime - snapshots[0].simTime;
    replayPreviousIndex = selectedSnapshot;
    updateScene(snapshots[selectedSnapshot], true);
  } else send({ type: "advance", steps: 1 });
});
document.querySelector<HTMLButtonElement>("#reset")!.addEventListener("click", () => { sessionId += 1; snapshots.length = 0; cameraImageHistory.clear(); selectedSnapshot = 0; latest = undefined; replayMode = false; isPolicyEnabled = false; isSmolVlaEnabled = false; lastPolicyChunkStart = -1; policyForecast = []; policyStatus.textContent = "policy: off · local SmolVLA bridge not checked"; forecastLabel.textContent = "forecast: none"; signalLabel.textContent = "signal: synthetic spatial calibration"; for (const ghost of ghostGeometries.values()) ghost.visible = false; document.querySelector<HTMLButtonElement>("#play")!.textContent = "Pause"; document.querySelector<HTMLButtonElement>("#policy-toggle")!.textContent = "Start demo policy"; smolVlaToggle.textContent = "Start SmolVLA"; send({ type: "reset", sessionId }); addLog(`reset session ${sessionId}`); });
document.querySelector<HTMLButtonElement>("#policy-toggle")!.addEventListener("click", (event) => {
  if (replayMode) { addLog("reset the live scene before starting policy control"); return; }
  isPolicyEnabled = !isPolicyEnabled;
  lastPolicyChunkStart = -1;
  const button = event.currentTarget as HTMLButtonElement;
  button.textContent = isPolicyEnabled ? "Stop demo policy" : "Start demo policy";
  policyStatus.textContent = isPolicyEnabled ? "policy: deterministic stub · instruction is not consumed" : "policy: off · SmolVLA runtime not installed";
  addLog(isPolicyEnabled ? `demo policy started; task input reserved for SmolVLA: ${taskInstruction.value}` : "demo policy stopped");
  if (isPolicyEnabled) {
    isPlaying = true;
    document.querySelector<HTMLButtonElement>("#play")!.textContent = "Pause";
    if (latest) {
      const firstActionTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ)) + 1;
      const actions = makeDemoActionChunk(latest, firstActionTick);
      send({ type: "preview-actions", actions, firstActionTick, stepsPerAction: Math.round(500 / CONTROL_HZ) });
    }
  }
});
smolVlaToggle.addEventListener("click", async () => {
  if (replayMode) { addLog("reset the live scene before starting SmolVLA"); return; }
  if (isSmolVlaEnabled) { isSmolVlaEnabled = false; smolVlaToggle.textContent = "Start SmolVLA"; policyStatus.textContent = "policy: off · SmolVLA stopped"; addLog("SmolVLA stopped"); return; }
  try {
    const health = await fetch("http://127.0.0.1:8765/health");
    const details = await health.json() as { controlEnabled?: boolean; model?: string };
    if (!health.ok) throw new Error(`bridge returned ${health.status}`);
    if (!details.controlEnabled) {
      policyStatus.textContent = `policy: ${details.model ?? "checkpoint"} is diagnostic-only; use Start demo policy for simulation motion`;
      smolVlaToggle.textContent = "SmolVLA needs task fine-tuning";
      smolVlaToggle.title = "The base checkpoint is not trained for this SO-100 task. Use a task-finetuned checkpoint to enable control.";
      addLog("SmolVLA control blocked: this checkpoint is not task-finetuned; demo policy remains available");
      return;
    }
  } catch (error) {
    policyStatus.textContent = "policy: SmolVLA bridge unavailable";
    addLog(`SmolVLA health check: ${error instanceof Error ? error.message : String(error)}`);
    return;
  }
  isPolicyEnabled = false; isSmolVlaEnabled = true; lastPolicyChunkStart = -1; smolVlaToggle.textContent = "Stop SmolVLA"; document.querySelector<HTMLButtonElement>("#policy-toggle")!.textContent = "Start demo policy"; policyStatus.textContent = "policy: SmolVLA bridge connected · waiting for action"; addLog(`SmolVLA started: ${taskInstruction.value}`);
});
document.querySelector<HTMLButtonElement>("#policy-preview")!.addEventListener("click", () => {
  if (!latest) return;
  const firstActionTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ)) + 1;
  const actions = makeDemoActionChunk(latest, firstActionTick);
  send({ type: "preview-actions", actions, firstActionTick, stepsPerAction: Math.round(500 / CONTROL_HZ) });
});
document.querySelector<HTMLButtonElement>("#record")!.addEventListener("click", async () => {
  if (!latest) return;
  const captured = latest;
  await drawCameras(captured);
  const episode = {
    schemaVersion: 1,
    episodeId: `fixture-${captured.sessionId}-${captured.physicsStep}`,
    source: { model: "google-deepmind/mujoco_menagerie/trs_so_arm100", engine: "MuJoCo WASM 4.1.0", physicsTimestepSeconds: PHYSICS_DT },
    coordinateConvention: "mujoco-z-up / three-y-up",
    actionConvention: { order: ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"], armUnits: "radians in fixture qpos", gripperUnits: "radians in fixture qpos" },
    observations: snapshots.map((snapshot) => ({ obsId: `${snapshot.sessionId}-${snapshot.physicsStep}`, sessionId: snapshot.sessionId, physicsStep: snapshot.physicsStep, simTime: snapshot.simTime, qpos: snapshot.qpos, bodies: snapshot.bodies, geomPoses: snapshot.geomPoses, cameras: snapshot.cameras, images: cameraImageHistory.get(`${snapshot.sessionId}-${snapshot.physicsStep}`) ?? (snapshot as ReplayObservation).images })),
  };
  const blob = new Blob([JSON.stringify(episode)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${episode.episodeId}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
  const observationsWithImages = episode.observations.filter((observation) => observation.images).length;
  addLog(`exported ${episode.observations.length} observations; ${observationsWithImages} include camera images`);
});
document.querySelector<HTMLButtonElement>("#load-replay")!.addEventListener("click", () => replayFile.click());
replayFile.addEventListener("change", async () => {
  const file = replayFile.files?.[0];
  if (!file) return;
  try {
    if (file.size > 200 * 1024 * 1024) throw new Error("Replay package exceeds the 200 MB limit");
    const episode = validateReplayEpisode(JSON.parse(await file.text()));
    snapshots.length = 0;
    cameraImageHistory.clear();
    snapshots.push(...episode.observations);
    selectedSnapshot = 0;
    replayMode = true;
    replayClock = 0;
    replayPreviousIndex = -1;
    isPlaying = false;
    document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
    signalLabel.textContent = "signal: synthetic spatial calibration · replay package";
    updateScene(snapshots[0], true);
    addLog(`loaded replay ${episode.episodeId} (${snapshots.length} observations)`);
  } catch (error) { addLog(`replay rejected: ${error instanceof Error ? error.message : String(error)}`); }
});
timeline.addEventListener("input", () => { selectedSnapshot = Number(timeline.value); const snapshot = snapshots[selectedSnapshot]; if (snapshot) { if (replayMode) { replayClock = snapshot.simTime - snapshots[0].simTime; replayPreviousIndex = selectedSnapshot; } updateScene(snapshot, true); } });
signalToggle.addEventListener("change", () => { if (latest) setProjectiveSignal(latest, signalCamera.value as "front" | "wrist"); });
signalCamera.addEventListener("change", () => { if (latest) { setProjectiveSignal(latest, signalCamera.value as "front" | "wrist"); void drawCameras(latest); } });
ghostToggle.addEventListener("change", () => { if (latest) updateGhost(latest); });
policyGhostToggle.addEventListener("change", updatePolicyGhosts);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.035);
function updatePointerRay(event: PointerEvent): void {
  const bounds = viewport.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -((event.clientY - bounds.top) / bounds.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
}
viewport.addEventListener("pointerdown", (event) => {
  updatePointerRay(event);
  const target = objects.get("red_cube");
  const hit = target ? raycaster.intersectObject(target, true)[0] : undefined;
  if (!hit) {
    addLog(target ? "drag ignored: press directly on red_cube" : "drag unavailable: red_cube mesh is not ready");
    return;
  }
  dragActive = true;
  viewport.classList.add("dragging");
  viewport.setPointerCapture(event.pointerId);
  addLog("drag started: red_cube");
});
viewport.addEventListener("pointermove", (event) => {
  if (!dragActive) return;
  updatePointerRay(event);
  const point = raycaster.ray.intersectPlane(dragPlane, new THREE.Vector3());
  if (point) send({ type: "drag", target: [point.x, -point.z, point.y] });
});
viewport.addEventListener("pointerup", (event) => {
  if (!dragActive) return;
  dragActive = false;
  viewport.classList.remove("dragging");
  viewport.releasePointerCapture(event.pointerId);
  send({ type: "drag", target: null });
  addLog("drag released");
});

void start().then(() => requestAnimationFrame(frame)).catch((error: unknown) => { statusElement.textContent = "renderer error"; addLog(error instanceof Error ? error.message : String(error)); });
