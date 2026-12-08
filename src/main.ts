import * as THREE from "three";
import { MeshBasicNodeMaterial, MeshStandardNodeMaterial, WebGPURenderer } from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { addStudio, POLICY_WORLD_LAYER, STUDIO_LAYER } from "./studio";
import { abs, color, dot, float, mix, normalView, oneMinus, positionViewDirection, positionWorld, pow, select, texture, uniform, uv, vec2, vec4 } from "three/tsl";
import "./styles.css";
import { CONTROL_HZ, PHYSICS_DT, type WorkerMessage, type WorkerSnapshot, type WorkerRequest } from "./protocol";
import { computeDeterministicAction } from "./policy";
import { projectMujocoPoint } from "./projection";
import { validateReplayEpisode, validateInspectionImages, type ReplayInspection, type ReplayObservation } from "./replay";
import { copyReadbackPixelsToImageData, getExactCameraImages, hasVisibleCameraContent, withRestoredScene } from "./camera";
import { isRedCubePlaced } from "./task";
import { attentionTextureBytes } from "./attention";
import { createDiagnostics } from "./diagnostics";
import { buildModelForkSummary, buildStageAnchors, COMPARE_ALL_MODELS, fixedJawCentroid, getModelStyle, resolveForkBracket, resolveForkReferenceObservation } from "./inspection";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("Application root is missing");

app.innerHTML = `
  <div class="shell">
    <header class="topbar"><div class="brand"><strong>VLA-LENS</strong><span>SO-100 white-box workbench</span></div><div class="status"><i></i><span id="engine-status">loading physics worker</span></div></header>
    <main class="workspace">
      <section class="viewport">
        <div id="viewport"></div>
        <div id="xray-callouts" class="xray-callouts"></div>
        <div class="viewport-hud-top">
          <span class="viewport-label">SO-100 · WHITE-BOX LENS</span>
          <span id="physics-badge" class="physics-badge" hidden></span>
        </div>
        <div id="fork-hud" class="fork-hud" hidden></div>
        <div id="camera-dock" class="camera-dock">
          <div class="camera-dock-head">
            <span>CAMERA FEEDS</span>
            <div class="camera-mode-switch" role="group" aria-label="Camera render style">
              <button type="button" id="cam-mode-studio" class="is-active">Studio 60fps</button>
              <button type="button" id="cam-mode-policy">Model input</button>
            </div>
          </div>
          <div class="camera-dock-grid">
            <figure><canvas id="front-camera" width="640" height="480"></canvas><figcaption id="front-caption">overhead · 60 fps</figcaption></figure>
            <figure><canvas id="wrist-camera" width="640" height="480"></canvas><figcaption id="wrist-caption">hand cam (rotating) · 60 fps</figcaption></figure>
          </div>
        </div>
        <div id="stage-bar" class="stage-bar" hidden></div>
      </section>
      <aside class="panel">
        <section>
          <h1>White-Box Flight Recorder</h1>
          <p>Audit where a policy looks, why checkpoints diverge, and whether contacts hold.</p>
          <div class="button-row" style="margin-top:12px">
            <button class="primary" id="play" title="Pause simulation">Pause</button>
            <button id="fork-tour" title="Guided tour of all 4 decision fork stages">Fork tour</button>
            <button id="load-replay">Load replay</button>
          </div>
          <div class="timeline" style="margin-top:14px"><div class="timeline-label"><span id="step-label">step 0</span><span id="time-label">0.000 s</span></div><input id="timeline" type="range" min="0" max="0" value="0" step="1" /><div id="timeline-markers" class="timeline-markers" hidden></div></div>
          <p id="replay-status" role="status" style="margin-top:10px">replay: live scene</p>
          <p id="task-status" style="margin-top:6px">task: placement not detected</p>
          <p id="policy-status" style="margin-top:6px">policy: off · task checkpoint not loaded</p>
        </section>
        <section>
          <h2>White-Box Inspector</h2>
          <div class="signal-controls"><label><input id="signal-toggle" type="checkbox" checked /> 3D attention heatmap</label><select id="signal-camera" aria-label="Signal camera"><option value="front">front (policy top)</option><option value="wrist">wrist (policy jaw)</option></select><label><input id="inspection-poses" type="checkbox" checked /> X-ray pose ghosts</label></div>
          <div id="inspection-controls" class="signal-controls" hidden><label>Stage <select id="inspection-stage" aria-label="Sampled observation"></select></label><label>Model <select id="inspection-model" aria-label="Inspection model"></select></label></div>
          <div id="ghost-legend" class="ghost-legend"><span><i style="background:#4fd1c5"></i>+1/30 s</span><span><i style="background:#f6ad55"></i>+8/30 s</span><span><i style="background:#fc8181"></i>+16/30 s</span></div>
          <p id="inspection-warning" style="margin-top:10px;color:#e2a46f"></p>
          <p id="signal-label" style="margin-top:10px">signal: synthetic spatial calibration</p>
          <p id="inspection-label" style="margin-top:6px"></p>
          <p id="forecast-label" style="margin-top:6px">forecast: none</p>
        </section>
        <section>
          <details class="lab-tools">
            <summary>Engineering &amp; live bridge</summary>
            <div class="lab-tools-body">
              <div class="button-row">
                <button id="step" title="Advance one physics step">Step</button>
                <button id="reset">Reset to live</button>
                <button id="policy-toggle">Start timing test</button>
                <button id="smolvla-toggle">Start SmolVLA</button>
                <button id="policy-preview">Preview timing path</button>
                <button id="record">Export replay JSON</button>
                <button id="load-local-demo" hidden>Load local demo</button>
                <input id="replay-file" type="file" accept="application/json" hidden />
              </div>
              <div class="signal-controls" style="margin-top:10px"><label><input id="ghost-toggle" type="checkbox" checked /> Playback +0.53 s ghost</label><label><input id="policy-ghost-toggle" type="checkbox" checked /> Live forecast ghost</label></div>
              <label class="task-control">Task <input id="task-instruction" value="Pick up the cube and place it in the box." /></label>
              <div class="readout"><div><dt>physics rate</dt><dd>${1 / PHYSICS_DT} Hz</dd></div><div><dt>control rate</dt><dd>${CONTROL_HZ} Hz</dd></div><div><dt>observations</dt><dd id="observation-label">0</dd></div><div><dt>session</dt><dd id="session-label">1</dd></div></div>
              <div class="log" id="log" style="margin-top:10px"></div>
            </div>
          </details>
        </section>
      </aside>
    </main>
    <footer class="footer"><span>SO-100 · MuJoCo WASM 4.1.0 · TSL depth occlusion</span><span id="backend-label">WebGPU renderer · WebGL2 backend</span></footer>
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
const replayStatus = document.querySelector<HTMLElement>("#replay-status")!;
const localDemoButton = document.querySelector<HTMLButtonElement>("#load-local-demo")!;
const signalToggle = document.querySelector<HTMLInputElement>("#signal-toggle")!;
const signalCamera = document.querySelector<HTMLSelectElement>("#signal-camera")!;
const inspectionControls = document.querySelector<HTMLElement>("#inspection-controls")!;
const inspectionModel = document.querySelector<HTMLSelectElement>("#inspection-model")!;
const inspectionStage = document.querySelector<HTMLSelectElement>("#inspection-stage")!;
const inspectionPoses = document.querySelector<HTMLInputElement>("#inspection-poses")!;
const inspectionLabel = document.querySelector<HTMLElement>("#inspection-label")!;
const inspectionWarning = document.querySelector<HTMLElement>("#inspection-warning")!;
const ghostToggle = document.querySelector<HTMLInputElement>("#ghost-toggle")!;
const policyGhostToggle = document.querySelector<HTMLInputElement>("#policy-ghost-toggle")!;
const ghostLegend = document.querySelector<HTMLElement>("#ghost-legend")!;
const physicsBadge = document.querySelector<HTMLElement>("#physics-badge")!;
const forkHud = document.querySelector<HTMLElement>("#fork-hud")!;
const stageBar = document.querySelector<HTMLElement>("#stage-bar")!;
const xrayCallouts = document.querySelector<HTMLElement>("#xray-callouts")!;
const cameraDock = document.querySelector<HTMLElement>("#camera-dock")!;
const camModeStudioButton = document.querySelector<HTMLButtonElement>("#cam-mode-studio")!;
const camModePolicyButton = document.querySelector<HTMLButtonElement>("#cam-mode-policy")!;
const frontCameraCanvas = document.querySelector<HTMLCanvasElement>("#front-camera")!;
const wristCameraCanvas = document.querySelector<HTMLCanvasElement>("#wrist-camera")!;
const frontCaption = document.querySelector<HTMLElement>("#front-caption")!;
const wristCaption = document.querySelector<HTMLElement>("#wrist-caption")!;
const forkTourButton = document.querySelector<HTMLButtonElement>("#fork-tour")!;
const timelineMarkers = document.querySelector<HTMLElement>("#timeline-markers")!;
const policyStatus = document.querySelector<HTMLElement>("#policy-status")!;
const taskStatus = document.querySelector<HTMLElement>("#task-status")!;
const forecastLabel = document.querySelector<HTMLElement>("#forecast-label")!;
const taskInstruction = document.querySelector<HTMLInputElement>("#task-instruction")!;
const smolVlaToggle = document.querySelector<HTMLButtonElement>("#smolvla-toggle")!;

const diagnosticSession = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
const diagnostics = createDiagnostics(async (events) => {
  if (!import.meta.env.DEV) return;
  const response = await fetch(new URL("__vla_diagnostics", document.baseURI), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ events }), keepalive: true });
  if (!response.ok) throw new Error(`diagnostic sink returned ${response.status}`);
});
function trace(event: string, fields: Record<string, string | number | boolean> = {}): void {
  if (import.meta.env.DEV) diagnostics.log(event, { sessionId: diagnosticSession, ...fields });
}
trace("app.start", { userAgent: navigator.userAgent, width: window.innerWidth, height: window.innerHeight });
window.addEventListener("error", (event) => trace("browser.error", { message: event.message || "unknown browser error" }));
window.addEventListener("unhandledrejection", (event) => trace("browser.unhandled_rejection", { message: event.reason instanceof Error ? event.reason.message : String(event.reason) }));
window.addEventListener("pagehide", () => void diagnostics.flush());
localDemoButton.hidden = !import.meta.env.DEV;
localDemoButton.textContent = "Load local diagnostic";

const worker = new Worker(new URL("./physics.worker.ts", import.meta.url), { type: "module" });
const send = (message: WorkerRequest) => worker.postMessage(message);
send({ type: "initialize", assetBaseUrl: new URL(import.meta.env.BASE_URL, document.baseURI).href });
const snapshots: WorkerSnapshot[] = [];
let latest: WorkerSnapshot | undefined;
let sessionId = 1;
let lastFrame = performance.now();
let selectedSnapshot = 0;
let cameraCaptureChain = Promise.resolve();
let cameraCaptureInFlight = false;
let lastAutomaticCameraCapture = 0;
let isPlaying = true;
let replayMode = false;
let replayClock = 0;
let replayPreviousIndex = -1;
let inspection: ReplayInspection | undefined;
let activeHeatmapModelId = "";
let initialDemoAutoLoaded = false;
let userTookManualAction = false;
let cameraRequestId = 0;
let cameraEpoch = 0;
let cameraFeedMode: "studio" | "policy" = "studio";
let replayLoadId = 0;
let lastForkHudRenderKey = "";
let lastStageBarRenderKey = "";
let currentInterpAlpha = 0;
let currentInterpNext: WorkerSnapshot | undefined;
let forkTourTimer: number | null = null;
let forkTourStep = 0;
const handCamRig = new THREE.Group();
const _tmpQuatC = new THREE.Quaternion();
const _tmpVecC = new THREE.Vector3();
let staleCameraRequests = 0;
let workerWarningCount = 0;
let lastWorkerWarningTrace = 0;
let renderStatsStarted = performance.now();
let previousRenderTime = renderStatsStarted;
let renderStatsCount = 0;
let maxRenderInterval = 0;
const emptyCameraReadbacks = { front: 0, wrist: 0 };
const lastEmptyCameraTrace = { front: 0, wrist: 0 };
let isPolicyEnabled = false;
let policyStartTick = 0;
let isSmolVlaEnabled = false;
let smolVlaInFlight = false;
let lastPolicyChunkStart = -1;
let policyForecast: WorkerSnapshot[] = [];
let placedSinceSimTime: number | null = null;
let renderer: WebGPURenderer;
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0c0e10");
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
camera.position.set(0.9, 0.64, 0.84);
camera.layers.enable(STUDIO_LAYER);
let orbit: OrbitControls;
let targetOrbitRadius = 0;
const geometryObjects = new Map<number, THREE.Mesh>();
const meshGeometries = new Map<number, THREE.BufferGeometry>();
const ghostGeometries = new Map<string, THREE.Mesh>();
const policyGhostGeometries = new Map<string, THREE.Mesh>();
const inspectionGhostGeometries = new Map<string, THREE.Mesh>();
const cameraImageHistory = new Map<string, { front: string; wrist: string }>();
const ghostProximalBodies = new Set(["Rotation_Pitch", "Upper_Arm"]);
const ghostEndEffectorBodies = new Set(["Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"]);
const AXIS_CONVERSION = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
const AXIS_CONVERSION_INV = AXIS_CONVERSION.clone().invert();
const _tmpQuatA = new THREE.Quaternion();
const _tmpQuatB = new THREE.Quaternion();
const _tmpVecA = new THREE.Vector3();
const _tmpVecB = new THREE.Vector3();
const _tmpColorA = new THREE.Color();
const _tmpColorB = new THREE.Color();
const XRAY_STAGE_COLORS = ["#4fd1c5", "#f6ad55", "#fc8181"] as const;
const XRAY_STAGE_OPACITIES = [0.78, 0.62, 0.48] as const;
const xrayMaterialCache = new Map<string, MeshBasicNodeMaterial>();
const waypointSphereGeometry = new THREE.SphereGeometry(0.0055, 12, 8);
type TrajectoryArc = { line: THREE.Line; geometry: THREE.BufferGeometry; posAttr: THREE.BufferAttribute; colorAttr: THREE.BufferAttribute; markers: THREE.Mesh[] };
const trajectoryArcPool = new Map<string, TrajectoryArc>();
const cameraTargets = new Map<"front" | "wrist", THREE.WebGLRenderTarget>();
const studioTargets = new Map<"front" | "wrist", THREE.WebGLRenderTarget>();
const pipScene = new THREE.Scene();
const pipCamera = new THREE.OrthographicCamera(0, 1, 1, 0, -1, 1);
const pipQuads = new Map<"front" | "wrist", THREE.Mesh>();
const neutralDepthTarget = new THREE.WebGLRenderTarget(1, 1, { format: THREE.RGBAFormat, type: THREE.UnsignedByteType, depthBuffer: true });
neutralDepthTarget.depthTexture = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType);
const projectViewProjection = uniform(new THREE.Matrix4());
const projectViewMatrix = uniform(new THREE.Matrix4());
const signalEnabled = uniform(1);
const depthNear = uniform(0.01);
const depthFar = uniform(10);
const depthToWindowScale = uniform(1);
const depthToWindowBias = uniform(0);
const depthTolerance = uniform(0.002);
const depthOnlyMaterial = new MeshBasicNodeMaterial({ colorWrite: false });
const projectedDepthTexture = texture(neutralDepthTarget.depthTexture);
const calibrationSignalBytes = new Uint8Array(64 * 48 * 4);
const calibrationSignalTexture = new THREE.DataTexture(calibrationSignalBytes, 64, 48, THREE.RGBAFormat);
calibrationSignalTexture.magFilter = THREE.LinearFilter;
calibrationSignalTexture.minFilter = THREE.LinearFilter;
calibrationSignalTexture.generateMipmaps = false;
const inspectionSignalBytes = new Uint8Array(8 * 6 * 4);
const inspectionSignalTexture = new THREE.DataTexture(inspectionSignalBytes, 8, 6, THREE.RGBAFormat);
inspectionSignalTexture.magFilter = THREE.LinearFilter;
inspectionSignalTexture.minFilter = THREE.LinearFilter;
inspectionSignalTexture.generateMipmaps = false;
const signalTexture = texture(inspectionSignalTexture);
let lastSignalKey = "";
let lastDepthCaptureMs = -Infinity;
let lastDepthKey = "";

function makeDemoActionChunk(snapshot: WorkerSnapshot, firstActionTick: number, length = 6): number[][] {
  return Array.from({ length }, (_, index) => computeDeterministicAction(snapshot, firstActionTick + index, policyStartTick));
}

function snapshotToPolicyState(snapshot: WorkerSnapshot): number[] {
  const degrees = (name: string): number => (snapshot.joints[name] ?? 0) * 180 / Math.PI;
  const jaw = snapshot.joints.Jaw ?? 0;
  const jawPercent = Math.max(0, Math.min(100, (jaw + 0.174) / (1.75 + 0.174) * 100));
  return [degrees("Rotation"), degrees("Pitch"), degrees("Elbow"), degrees("Wrist_Pitch"), degrees("Wrist_Roll"), jawPercent];
}

async function requestSmolVlaChunk(snapshot: WorkerSnapshot, firstActionTick: number): Promise<void> {
  if (smolVlaInFlight) return;
  smolVlaInFlight = true;
  try {
    // Capture after the policy observation is selected so the image and joint
    // state describe the same MuJoCo tick.
    await drawCameras(snapshot, { encodeJpeg: true });
    if (replayMode || !isSmolVlaEnabled || sessionId !== snapshot.sessionId) return;
    const cameraImages = getExactCameraImages(cameraImageHistory, snapshot.sessionId, snapshot.physicsStep);
    if (!cameraImages) {
      policyStatus.textContent = "policy: waiting for valid front and wrist camera frames";
      return;
    }
    const response = await fetch("http://127.0.0.1:8765/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ state: snapshotToPolicyState(snapshot), front: cameraImages.front, wrist: cameraImages.wrist, task: taskInstruction.value, applyTick: firstActionTick }) });
    const result = await response.json() as { actions?: number[][]; source?: string; latencyMs?: number; error?: string; firstActionTick?: number; controlEnabled?: boolean };
    if (replayMode || !isSmolVlaEnabled || sessionId !== snapshot.sessionId) return;
    if (!response.ok || !result.actions?.length) throw new Error(result.error ?? `bridge returned ${response.status}`);
    if (!result.controlEnabled) throw new Error("checkpoint is diagnostic-only; fine-tune a task checkpoint before control");
    const appliedTick = Number.isInteger(result.firstActionTick) ? result.firstActionTick! : firstActionTick;
    send({ type: "apply-action", chunk: { firstActionTick: appliedTick, strideTicks: 1, actions: result.actions } });
    send({ type: "preview-actions", actions: result.actions.slice(0, 12), firstActionTick: appliedTick, stepsPerAction: Math.round(500 / CONTROL_HZ), source: result.source ?? "SmolVLA" });
    policyStatus.textContent = `policy: ${result.source ?? "SmolVLA"} · ${result.latencyMs ?? "?"} ms`; addLog(`SmolVLA action chunk received: ${result.actions.length} actions`);
  } catch (error) {
    policyStatus.textContent = `policy: SmolVLA bridge error · ${error instanceof Error ? error.message : String(error)}`;
    addLog(`SmolVLA bridge: ${error instanceof Error ? error.message : String(error)}`);
    isSmolVlaEnabled = false; smolVlaToggle.textContent = "Start SmolVLA";
  } finally { smolVlaInFlight = false; }
}

function createXrayGhostMaterial(hexColor: string, opacityScale: number): MeshBasicNodeMaterial {
  const material = new MeshBasicNodeMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const ndotv = abs(dot(normalView.normalize(), positionViewDirection.normalize())).clamp(0, 1);
  const fresnel = pow(oneMinus(ndotv), float(2.0));
  material.colorNode = color(hexColor);
  material.opacityNode = mix(float(0.10), float(0.82), fresnel).mul(opacityScale);
  return material;
}

function applyMujocoTransform(target: THREE.Object3D, position: readonly number[], quaternion: readonly number[]): void {
  target.position.set(position[0], position[2], -position[1]);
  _tmpQuatA.set(quaternion[1], quaternion[2], quaternion[3], quaternion[0]);
  target.quaternion.copy(AXIS_CONVERSION).multiply(_tmpQuatA).multiply(AXIS_CONVERSION_INV);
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
      if (!pose.bodyName || pose.bodyName === "world") mesh.layers.set(POLICY_WORLD_LAYER);
      else mesh.castShadow = true;
      scene.add(mesh);
      geometryObjects.set(pose.id, mesh);
    }
    applyMujocoTransform(geometryObjects.get(pose.id)!, pose.position, pose.quaternion);
  }
}

function interpolateGeometries(a: WorkerSnapshot, b: WorkerSnapshot, alpha: number): void {
  if (a.geomPoses.length !== b.geomPoses.length) return;
  for (let index = 0; index < a.geomPoses.length; index += 1) {
    const poseA = a.geomPoses[index];
    const poseB = b.geomPoses[index];
    if (poseA.id !== poseB.id) continue;
    const object = geometryObjects.get(poseA.id);
    if (!object) continue;
    _tmpVecA.set(poseA.position[0], poseA.position[2], -poseA.position[1]);
    _tmpVecB.set(poseB.position[0], poseB.position[2], -poseB.position[1]);
    object.position.copy(_tmpVecA).lerp(_tmpVecB, alpha);
    _tmpQuatA.set(poseA.quaternion[1], poseA.quaternion[2], poseA.quaternion[3], poseA.quaternion[0]);
    _tmpQuatA.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
    _tmpQuatB.set(poseB.quaternion[1], poseB.quaternion[2], poseB.quaternion[3], poseB.quaternion[0]);
    _tmpQuatB.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
    object.quaternion.copy(_tmpQuatA).slerp(_tmpQuatB, alpha);
  }
}

function getXrayMaterial(hexColor: string, opacityScale: number): MeshBasicNodeMaterial {
  const key = `${hexColor}:${opacityScale.toFixed(2)}`;
  let material = xrayMaterialCache.get(key);
  if (!material) {
    material = createXrayGhostMaterial(hexColor, opacityScale);
    xrayMaterialCache.set(key, material);
  }
  return material;
}

function hideAllTrajectoryArcs(): void {
  for (const arc of trajectoryArcPool.values()) {
    arc.line.visible = false;
    for (const marker of arc.markers) marker.visible = false;
  }
}

function setTrajectoryArc(
  key: string,
  currentTip: THREE.Vector3 | null,
  stageTips: THREE.Vector3[],
  stageColors: readonly string[],
  renderOrderBase = 15,
): void {
  let arc = trajectoryArcPool.get(key);
  if (!arc) {
    const geometry = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(new Float32Array(12), 3);
    const colorAttr = new THREE.BufferAttribute(new Float32Array(12), 3);
    geometry.setAttribute("position", posAttr);
    geometry.setAttribute("color", colorAttr);
    geometry.setDrawRange(0, 0);
    const line = new THREE.Line(
      geometry,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.92, depthTest: false, depthWrite: false }),
    );
    line.renderOrder = renderOrderBase;
    line.frustumCulled = false;
    line.visible = false;
    scene.add(line);
    arc = { line, geometry, posAttr, colorAttr, markers: [] };
    trajectoryArcPool.set(key, arc);
  }
  for (let index = 0; index < Math.max(arc.markers.length, stageTips.length); index += 1) {
    let marker = arc.markers[index];
    const point = stageTips[index];
    if (point) {
      const hex = stageColors[Math.min(index, stageColors.length - 1)] ?? "#4fd1c5";
      if (!marker) {
        marker = new THREE.Mesh(
          waypointSphereGeometry,
          new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.92, depthTest: false, depthWrite: false }),
        );
        marker.renderOrder = renderOrderBase + 1 + index;
        scene.add(marker);
        arc.markers.push(marker);
      } else {
        (marker.material as THREE.MeshBasicMaterial).color.set(hex);
      }
      marker.visible = true;
      marker.position.copy(point);
    } else if (marker) {
      marker.visible = false;
    }
  }
  if (!currentTip || stageTips.length === 0) {
    arc.line.visible = false;
    return;
  }
  const points = [currentTip, ...stageTips];
  const count = Math.min(4, points.length);
  const positions = arc.posAttr.array as Float32Array;
  const colors = arc.colorAttr.array as Float32Array;
  const currentColor = _tmpColorA.set("#e8ecef");
  for (let index = 0; index < count; index += 1) {
    positions[index * 3] = points[index].x;
    positions[index * 3 + 1] = points[index].y;
    positions[index * 3 + 2] = points[index].z;
    const stageColor = index === 0 ? currentColor : _tmpColorB.set(stageColors[Math.min(index - 1, stageColors.length - 1)]);
    colors[index * 3] = stageColor.r;
    colors[index * 3 + 1] = stageColor.g;
    colors[index * 3 + 2] = stageColor.b;
  }
  arc.posAttr.needsUpdate = true;
  arc.colorAttr.needsUpdate = true;
  arc.geometry.setDrawRange(0, count);
  arc.geometry.computeBoundingSphere();
  arc.line.visible = true;
}

function currentWristTip(snapshot: WorkerSnapshot): THREE.Vector3 | null {
  const wristBody = snapshot.bodies.Fixed_Jaw;
  if (wristBody) return new THREE.Vector3(wristBody.position[0], wristBody.position[2], -wristBody.position[1]);
  const wristGeom = snapshot.geomPoses.find((pose) => pose.bodyName === "Fixed_Jaw");
  return wristGeom ? new THREE.Vector3(wristGeom.position[0], wristGeom.position[2], -wristGeom.position[1]) : null;
}

function hideGhostPool(pool: Map<string, THREE.Mesh>): void {
  for (const ghost of pool.values()) ghost.visible = false;
}

function setXrayGhostPose(
  pool: Map<string, THREE.Mesh>,
  key: string,
  material: MeshBasicNodeMaterial,
  renderOrder: number,
  geomId: number,
  position: readonly number[],
  quaternion: readonly number[],
): void {
  let ghost = pool.get(key);
  if (!ghost) {
    const source = geometryObjects.get(geomId);
    if (!source) return;
    ghost = new THREE.Mesh(source.geometry, material);
    scene.add(ghost);
    pool.set(key, ghost);
  }
  ghost.material = material;
  ghost.renderOrder = renderOrder;
  ghost.visible = true;
  applyMujocoTransform(ghost, position, quaternion);
}

function resolvedHeatmapModelId(): string {
  if (!inspection) return "";
  if (inspectionModel.value && inspectionModel.value !== COMPARE_ALL_MODELS) return inspectionModel.value;
  if (activeHeatmapModelId && inspection.models.some((model) => model.modelId === activeHeatmapModelId)) {
    return activeHeatmapModelId;
  }
  const preferred = inspection.models.find((model) => model.modelId === "sim001000")
    ?? inspection.models[inspection.models.length - 1];
  return preferred?.modelId ?? "";
}

function setInterpolatedXrayGhostPose(
  pool: Map<string, THREE.Mesh>,
  key: string,
  material: MeshBasicNodeMaterial,
  renderOrder: number,
  geomId: number,
  posA: readonly number[],
  quatA: readonly number[],
  posB: readonly number[],
  quatB: readonly number[],
  t: number,
): void {
  let ghost = pool.get(key);
  if (!ghost) {
    const source = geometryObjects.get(geomId);
    if (!source) return;
    ghost = new THREE.Mesh(source.geometry, material);
    scene.add(ghost);
    pool.set(key, ghost);
  }
  ghost.material = material;
  ghost.renderOrder = renderOrder;
  ghost.visible = true;
  _tmpVecA.set(posA[0], posA[2], -posA[1]);
  if (t > 0) {
    _tmpVecB.set(posB[0], posB[2], -posB[1]);
    _tmpVecA.lerp(_tmpVecB, t);
  }
  ghost.position.copy(_tmpVecA);
  _tmpQuatA.set(quatA[1], quatA[2], quatA[3], quatA[0]);
  _tmpQuatA.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
  if (t > 0) {
    _tmpQuatB.set(quatB[1], quatB[2], quatB[3], quatB[0]);
    _tmpQuatB.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
    _tmpQuatA.slerp(_tmpQuatB, t);
  }
  ghost.quaternion.copy(_tmpQuatA);
}

function updateGhost(): { tips: THREE.Vector3[]; calloutPos: THREE.Vector3 | null } {
  const activeKeys = new Set<string>();
  const stageTips: THREE.Vector3[] = [];
  let calloutPos: THREE.Vector3 | null = null;
  const hasModelInspection = Boolean(replayMode && inspection && inspectionPoses.checked);
  if (replayMode && ghostToggle.checked && !hasModelInspection && snapshots.length > 1) {
    const offsets = [4, 10, 16];
    const stageIndices = [...new Set(offsets.map((offset) => Math.min(selectedSnapshot + offset, snapshots.length - 1)).filter((index) => index > selectedSnapshot))];
    const finalStageIndex = stageIndices.length - 1;
    stageIndices.forEach((frameIndex, stageIndex) => {
      const future = snapshots[frameIndex];
      if (stageIndex === finalStageIndex) {
        const material = getXrayMaterial(XRAY_STAGE_COLORS[stageIndex], XRAY_STAGE_OPACITIES[stageIndex]);
        const proximalMaterial = getXrayMaterial(XRAY_STAGE_COLORS[stageIndex], XRAY_STAGE_OPACITIES[stageIndex] * 0.42);
        for (const pose of future.geomPoses) {
          const isDistal = ghostEndEffectorBodies.has(pose.bodyName);
          const isProximal = ghostProximalBodies.has(pose.bodyName);
          if (!isDistal && !isProximal) continue;
          const key = `final-${pose.id}`;
          activeKeys.add(key);
          setXrayGhostPose(ghostGeometries, key, isDistal ? material : proximalMaterial, isDistal ? 12 : 9, pose.id, pose.position, pose.quaternion);
        }
      }
      const tip = currentWristTip(future);
      if (tip) {
        stageTips.push(tip);
        if (stageIndex === finalStageIndex) calloutPos = tip.clone();
      }
    });
  }
  for (const [key, ghost] of ghostGeometries) if (!activeKeys.has(key)) ghost.visible = false;
  return { tips: stageTips, calloutPos };
}

function updatePolicyGhosts(): { tips: THREE.Vector3[]; calloutPos: THREE.Vector3 | null } {
  const activeKeys = new Set<string>();
  const stageTips: THREE.Vector3[] = [];
  let calloutPos: THREE.Vector3 | null = null;
  if (!replayMode && policyGhostToggle.checked && policyForecast.length > 0) {
    const forecastFrames = [...new Set([0, Math.floor((policyForecast.length - 1) / 2), policyForecast.length - 1])];
    const finalDisplayIndex = forecastFrames.length - 1;
    forecastFrames.forEach((frameIndex, displayIndex) => {
      const future = policyForecast[frameIndex];
      if (displayIndex === finalDisplayIndex) {
        const material = getXrayMaterial(XRAY_STAGE_COLORS[displayIndex], XRAY_STAGE_OPACITIES[displayIndex]);
        const proximalMaterial = getXrayMaterial(XRAY_STAGE_COLORS[displayIndex], XRAY_STAGE_OPACITIES[displayIndex] * 0.42);
        for (const pose of future.geomPoses) {
          const isDistal = ghostEndEffectorBodies.has(pose.bodyName);
          const isProximal = ghostProximalBodies.has(pose.bodyName);
          if (!isDistal && !isProximal) continue;
          const key = `final-${pose.id}`;
          activeKeys.add(key);
          setXrayGhostPose(policyGhostGeometries, key, isDistal ? material : proximalMaterial, isDistal ? 12 : 9, pose.id, pose.position, pose.quaternion);
        }
      }
      const tip = currentWristTip(future);
      if (tip) {
        stageTips.push(tip);
        if (displayIndex === finalDisplayIndex) calloutPos = tip.clone();
      }
    });
  }
  for (const [key, ghost] of policyGhostGeometries) if (!activeKeys.has(key)) ghost.visible = false;
  return { tips: stageTips, calloutPos };
}

function targetWristTip(
  target: { robotGeomTransforms: readonly { id: number; position: readonly number[] }[] },
  wristGeomIds: ReadonlySet<number>,
): THREE.Vector3 | null {
  let tipAccum: THREE.Vector3 | null = null;
  let tipCount = 0;
  for (const pose of target.robotGeomTransforms) {
    if (!wristGeomIds.has(pose.id)) continue;
    tipAccum ??= new THREE.Vector3();
    tipAccum.x += pose.position[0];
    tipAccum.y += pose.position[2];
    tipAccum.z += -pose.position[1];
    tipCount += 1;
  }
  return tipAccum && tipCount > 0 ? tipAccum.divideScalar(tipCount) : null;
}

type InspectionArcDescriptor = { key: string; label: string; color: string; tips: THREE.Vector3[]; colors: string[] };
type XrayCalloutDescriptor = { key: string; label: string; color: string; worldPos: THREE.Vector3 };
let activeXrayCallouts: XrayCalloutDescriptor[] = [];
const calloutPool = new Map<string, HTMLDivElement>();

function updateInspectionGhosts(snapshot: WorkerSnapshot, simTime?: number): InspectionArcDescriptor[] {
  const active = new Set<string>();
  const arcs: InspectionArcDescriptor[] = [];
  const wristGeomIds = new Set(snapshot.geomPoses.filter((pose) => pose.bodyName === "Fixed_Jaw").map((pose) => pose.id));
  const distalGeomIds = new Set(snapshot.geomPoses.filter((pose) => ghostEndEffectorBodies.has(pose.bodyName)).map((pose) => pose.id));
  const proximalGeomIds = new Set(snapshot.geomPoses.filter((pose) => ghostProximalBodies.has(pose.bodyName)).map((pose) => pose.id));
  const bracket = replayMode && inspectionPoses.checked && inspection
    ? resolveForkBracket(snapshots as ReplayObservation[], selectedSnapshot, simTime)
    : null;
  const gtFuture = snapshots[Math.min(selectedSnapshot + 16, snapshots.length - 1)] as ReplayObservation | undefined;
  const gtMujoco = gtFuture ? fixedJawCentroid(gtFuture.geomPoses, wristGeomIds) : null;
  const gtTip = gtMujoco ? new THREE.Vector3(gtMujoco[0], gtMujoco[2], -gtMujoco[1]) : null;
  const currentMujocoCentroid = fixedJawCentroid(snapshot.geomPoses, wristGeomIds);
  const currentTip = currentMujocoCentroid
    ? new THREE.Vector3(currentMujocoCentroid[0], currentMujocoCentroid[2], -currentMujocoCentroid[1])
    : currentWristTip(snapshot);
  if (bracket && inspection) {
    const prevResults = bracket.prev.modelResults;
    const nextResults = bracket.next.modelResults;
    if (prevResults && nextResults) {
      if (inspectionModel.value === COMPARE_ALL_MODELS) {
        inspection.models.forEach((model, modelIndex) => {
          const prevRes = prevResults[model.modelId];
          const nextRes = nextResults[model.modelId] ?? prevRes;
          if (!prevRes || prevRes.targetPoses.length === 0) return;
          const style = getModelStyle(model.modelId, modelIndex);
          const material = getXrayMaterial(style.color, 0.80);
          const proximalMaterial = getXrayMaterial(style.color, 0.34);
          const prevFinal = prevRes.targetPoses[prevRes.targetPoses.length - 1];
          const nextFinal = nextRes.targetPoses[nextRes.targetPoses.length - 1] ?? prevFinal;
          const nextById = new Map(nextFinal.robotGeomTransforms.map((p) => [p.id, p]));
          for (const pose of prevFinal.robotGeomTransforms) {
            const isDistal = distalGeomIds.has(pose.id);
            const isProximal = proximalGeomIds.has(pose.id);
            if (!isDistal && !isProximal) continue;
            const nextPose = nextById.get(pose.id) ?? pose;
            const key = `fork-${model.modelId}-${pose.id}`;
            active.add(key);
            setInterpolatedXrayGhostPose(
              inspectionGhostGeometries,
              key,
              isDistal ? material : proximalMaterial,
              isDistal ? 10 + modelIndex : 7 + modelIndex,
              pose.id,
              pose.position,
              pose.quaternion,
              nextPose.position,
              nextPose.quaternion,
              bracket.t,
            );
          }
          const modelTips: THREE.Vector3[] = [];
          prevRes.targetPoses.forEach((target, idx) => {
            const pTip = targetWristTip(target, wristGeomIds);
            const nTarget = nextRes.targetPoses[idx] ?? target;
            const nTip = targetWristTip(nTarget, wristGeomIds);
            if (pTip && nTip) {
              modelTips.push(bracket.t > 0 ? pTip.clone().lerp(nTip, bracket.t) : pTip);
            } else if (pTip) {
              modelTips.push(pTip);
            }
          });
          if (modelTips.length > 0) {
            const finalTip = modelTips[modelTips.length - 1];
            const errMm = gtTip ? Math.round(finalTip.distanceTo(gtTip) * 1000) : null;
            const reachMm = currentTip ? Math.round(finalTip.distanceTo(currentTip) * 1000) : null;
            const metricLabel = errMm !== null
              ? `${style.shortLabel} err ${errMm}mm`
              : reachMm !== null ? `${style.shortLabel} Δ${reachMm}mm` : style.shortLabel;
            arcs.push({
              key: `fork-${model.modelId}`,
              label: metricLabel,
              color: style.color,
              tips: modelTips,
              colors: [style.color, style.color, style.color],
            });
          }
        });
      } else {
        const prevRes = prevResults[inspectionModel.value];
        const nextRes = nextResults[inspectionModel.value] ?? prevRes;
        if (prevRes) {
          const singleTips: THREE.Vector3[] = [];
          const finalIndex = prevRes.targetPoses.length - 1;
          prevRes.targetPoses.forEach((target, index) => {
            const nextTarget = nextRes.targetPoses[index] ?? target;
            if (index === finalIndex) {
              const nextById = new Map(nextTarget.robotGeomTransforms.map((p) => [p.id, p]));
              const material = getXrayMaterial(XRAY_STAGE_COLORS[index], XRAY_STAGE_OPACITIES[index]);
              const proximalMaterial = getXrayMaterial(XRAY_STAGE_COLORS[index], XRAY_STAGE_OPACITIES[index] * 0.42);
              for (const pose of target.robotGeomTransforms) {
                const isDistal = distalGeomIds.has(pose.id);
                const isProximal = proximalGeomIds.has(pose.id);
                if (!isDistal && !isProximal) continue;
                const nextPose = nextById.get(pose.id) ?? pose;
                const key = `${index}-${pose.id}`;
                active.add(key);
                setInterpolatedXrayGhostPose(
                  inspectionGhostGeometries,
                  key,
                  isDistal ? material : proximalMaterial,
                  isDistal ? 12 : 9,
                  pose.id,
                  pose.position,
                  pose.quaternion,
                  nextPose.position,
                  nextPose.quaternion,
                  bracket.t,
                );
              }
            }
            const pTip = targetWristTip(target, wristGeomIds);
            const nTip = targetWristTip(nextTarget, wristGeomIds);
            if (pTip && nTip) singleTips.push(bracket.t > 0 ? pTip.clone().lerp(nTip, bracket.t) : pTip);
            else if (pTip) singleTips.push(pTip);
          });
          if (singleTips.length > 0) {
            arcs.push({
              key: "primary",
              label: `${inspectionModel.value} +0.53s`,
              color: XRAY_STAGE_COLORS[Math.min(2, singleTips.length - 1)],
              tips: singleTips,
              colors: [...XRAY_STAGE_COLORS],
            });
          }
        }
      }
    }
  }
  for (const [key, ghost] of inspectionGhostGeometries) if (!active.has(key)) ghost.visible = false;
  return arcs;
}

function updateGhostLegend(): void {
  const isCompareFork = Boolean(replayMode && inspection && inspectionModel.value === COMPARE_ALL_MODELS);
  if (isCompareFork && inspection) {
    // Compare-all swatches live inside the top-left #fork-hud panel; avoid duplicating them here.
    ghostLegend.hidden = true;
    ghostLegend.replaceChildren();
    return;
  }
  ghostLegend.hidden = false;
  ghostLegend.replaceChildren(...(["+1/30 s", "+8/30 s", "+16/30 s"] as const).map((label, index) => {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = XRAY_STAGE_COLORS[index];
    item.append(swatch, label);
    return item;
  }));
}

function updateAllGhosts(snapshot: WorkerSnapshot, simTime?: number, nextSnapshot?: WorkerSnapshot, alpha = 0): void {
  const inspectionArcs = updateInspectionGhosts(snapshot, simTime);
  const policyInfo = updatePolicyGhosts();
  const recordedInfo = updateGhost();
  const jawPose = interpolatedBodyPose(snapshot, "Fixed_Jaw", nextSnapshot, alpha);
  const currentTip = jawPose?.position ?? currentWristTip(snapshot);
  const activeArcKeys = new Set<string>();
  const callouts: XrayCalloutDescriptor[] = [];
  if (inspectionArcs.length > 0) {
    inspectionArcs.forEach((arc, index) => {
      activeArcKeys.add(arc.key);
      setTrajectoryArc(arc.key, currentTip, arc.tips, arc.colors, 15 + index * 4);
      const tip = arc.tips[arc.tips.length - 1];
      if (tip) callouts.push({ key: arc.key, label: arc.label, color: arc.color, worldPos: tip.clone() });
    });
  } else {
    const isPolicy = policyInfo.tips.length > 0;
    const fallbackTips = isPolicy ? policyInfo.tips : recordedInfo.tips;
    const calloutPos = isPolicy ? policyInfo.calloutPos : recordedInfo.calloutPos;
    if (fallbackTips.length > 0) {
      activeArcKeys.add("primary");
      setTrajectoryArc("primary", currentTip, fallbackTips, XRAY_STAGE_COLORS, 15);
      if (calloutPos) {
        callouts.push({
          key: isPolicy ? "policy-horizon" : "gt-horizon",
          label: isPolicy ? "POLICY +0.40s" : "FUTURE +0.53s",
          color: "#fc8181",
          worldPos: calloutPos,
        });
      }
    }
  }
  activeXrayCallouts = callouts;
  for (const key of trajectoryArcPool.keys()) {
    if (!activeArcKeys.has(key)) setTrajectoryArc(key, null, [], XRAY_STAGE_COLORS);
  }
  updateGhostLegend();
  if (replayMode) {
    if (inspectionArcs.length > 0) {
      forecastLabel.textContent = inspectionModel.value === COMPARE_ALL_MODELS
        ? `x-ray decision fork: ${inspectionArcs.length} models (+16/30 s gripper targets)`
        : `x-ray decision: ${inspectionModel.value} · +0.53 s target + arc`;
    } else if (recordedInfo.tips.length > 0) {
      forecastLabel.textContent = "x-ray horizon: ground-truth gripper +0.53 s ahead";
    } else {
      forecastLabel.textContent = "forecast: none";
    }
  }
}

function renderXrayCallouts(): void {
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;
  if (width <= 0 || height <= 0 || activeXrayCallouts.length === 0) {
    for (const el of calloutPool.values()) el.hidden = true;
    return;
  }
  const activeKeys = new Set<string>();
  const entries: Array<{ item: XrayCalloutDescriptor; x: number; y: number }> = [];
  const projected = new THREE.Vector3();
  for (const item of activeXrayCallouts) {
    projected.copy(item.worldPos).project(camera);
    if (projected.z < -1 || projected.z > 1) continue;
    const x = (projected.x * 0.5 + 0.5) * width;
    const y = (-projected.y * 0.5 + 0.5) * height;
    if (x < 12 || x > width - 12 || y < 12 || y > height - 12) continue;
    entries.push({ item, x, y });
  }
  entries.sort((a, b) => a.y - b.y);
  for (let i = 1; i < entries.length; i++) {
    for (let j = 0; j < i; j++) {
      if (Math.abs(entries[i].x - entries[j].x) < 160 && entries[i].y - entries[j].y < 24) {
        entries[i].y = entries[j].y + 24;
      }
    }
  }
  entries.forEach(({ item, x, y }) => {
    activeKeys.add(item.key);
    let el = calloutPool.get(item.key);
    if (!el) {
      el = document.createElement("div");
      el.className = "xray-callout";
      const dotEl = document.createElement("i");
      const textEl = document.createElement("span");
      el.append(dotEl, textEl);
      xrayCallouts.append(el);
      calloutPool.set(item.key, el);
    }
    const dotEl = el.firstElementChild as HTMLElement;
    const textEl = el.lastElementChild as HTMLElement;
    dotEl.style.background = item.color;
    el.style.borderColor = item.color;
    textEl.textContent = item.label;
    el.style.transform = `translate3d(${Math.round(x + 10)}px, ${Math.round(y - 11)}px, 0)`;
    el.hidden = false;
  });
  for (const [key, el] of calloutPool) {
    if (!activeKeys.has(key)) el.hidden = true;
  }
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
  const cornerCalibration = new URLSearchParams(location.search).get("calibration") === "corners";
  if (!projected.visible && !cornerCalibration) return;
  const width = 64;
  const height = 48;
  for (let row = 0; row < height; row += 1) {
    const v = row / (height - 1);
    for (let column = 0; column < width; column += 1) {
      const u = column / (width - 1);
      const radius = ((u - projected.u) ** 2 + (v - (1 - projected.v)) ** 2) / 0.002;
      // Texture rows begin at the bottom: lower-left, lower-right, upper-left, upper-right.
      const value = cornerCalibration ? Math.round(255 * (row < height / 2 ? (column < width / 2 ? 0.55 : 0.8) : (column < width / 2 ? 0.2 : 1))) : Math.round(255 * Math.exp(-radius));
      const offset = (row * width + column) * 4;
      calibrationSignalBytes[offset] = value;
      calibrationSignalBytes[offset + 1] = value;
      calibrationSignalBytes[offset + 2] = value;
      calibrationSignalBytes[offset + 3] = 255;
    }
  }
  calibrationSignalTexture.needsUpdate = true;
  if (signalTexture.value !== calibrationSignalTexture) signalTexture.value = calibrationSignalTexture;
  lastSignalKey = "";
}

function buildInspectionSignal(snapshot: WorkerSnapshot, cameraName: "front" | "wrist"): boolean {
  const heatmapModel = resolvedHeatmapModelId();
  const obs = snapshot as ReplayObservation;
  const direct = obs.modelResults?.[heatmapModel];
  const ref = !direct ? resolveForkReferenceObservation(snapshots as ReplayObservation[], selectedSnapshot) : null;
  const refObs = direct ? obs : ref?.obs;
  const result = direct ?? ref?.obs.modelResults?.[heatmapModel];
  if (!inspection || !result || !refObs) return false;
  const key = `${inspection.replayDigest}:${refObs.obsId}:${cameraName}:${heatmapModel}`;
  if (key !== lastSignalKey || signalTexture.value !== inspectionSignalTexture) {
    const signal = result.signals[cameraName];
    const [low, high] = inspection.attentionScale;
    const bytes = attentionTextureBytes(signal.values, 8, 6, low, high);
    inspectionSignalBytes.set(bytes);
    inspectionSignalTexture.needsUpdate = true;
    if (signalTexture.value !== inspectionSignalTexture) signalTexture.value = inspectionSignalTexture;
    lastSignalKey = key;
  }
  return true;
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
  if (inspection) {
    signalEnabled.value = signalToggle.checked && buildInspectionSignal(snapshot, cameraName) ? 1 : 0;
  } else {
    signalEnabled.value = signalToggle.checked ? 1 : 0;
    buildCalibrationSignal(snapshot, cameraName);
  }
}

function cameraFromSnapshot(
  snapshot: WorkerSnapshot,
  name: "front" | "wrist",
  layer: number = POLICY_WORLD_LAYER,
  nextSnapshot?: WorkerSnapshot,
  alpha = 0,
): THREE.PerspectiveCamera {
  const pose = snapshot.cameras[name];
  const cameraObject = new THREE.PerspectiveCamera(pose.fovy, pose.width / pose.height, 0.01, 10);
  cameraObject.layers.enable(layer);
  cameraObject.position.set(pose.position[0], pose.position[2], -pose.position[1]);
  const rotation = pose.rotation;
  const matrix = new THREE.Matrix4().set(rotation[0], rotation[1], rotation[2], 0, rotation[3], rotation[4], rotation[5], 0, rotation[6], rotation[7], rotation[8], 0, 0, 0, 0, 1);
  const sourceRotation = new THREE.Quaternion().setFromRotationMatrix(matrix);
  // Both camera systems already use local +Y up and look along local -Z.
  cameraObject.quaternion.copy(AXIS_CONVERSION).multiply(sourceRotation);
  const nextPose = nextSnapshot?.cameras[name];
  if (nextPose && alpha > 0) {
    _tmpVecA.set(nextPose.position[0], nextPose.position[2], -nextPose.position[1]);
    cameraObject.position.lerp(_tmpVecA, alpha);
    const nRot = nextPose.rotation;
    const nMat = new THREE.Matrix4().set(nRot[0], nRot[1], nRot[2], 0, nRot[3], nRot[4], nRot[5], 0, nRot[6], nRot[7], nRot[8], 0, 0, 0, 0, 1);
    _tmpQuatA.setFromRotationMatrix(nMat);
    _tmpQuatB.copy(AXIS_CONVERSION).multiply(_tmpQuatA);
    cameraObject.quaternion.slerp(_tmpQuatB, alpha);
  }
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
  const ambient = new THREE.HemisphereLight("#eef4f1", "#3a4245", 1.65);
  ambient.layers.set(POLICY_WORLD_LAYER);
  scene.add(ambient);
  const key = new THREE.DirectionalLight("#fff8eb", 2.2);
  key.layers.set(POLICY_WORLD_LAYER);
  key.position.set(1.3, 2.2, 1.4);
  scene.add(key);
  const fill = new THREE.DirectionalLight("#dce9f2", 0.95);
  fill.layers.set(POLICY_WORLD_LAYER);
  fill.position.set(-1.1, 1.5, 1.6);
  scene.add(fill);
  addStudio(scene);

  // Physical hand-mounted Eye-in-Hand camera housing bolted flush onto Fixed_Jaw in STUDIO_LAYER.
  const camBody = new THREE.Mesh(
    new THREE.BoxGeometry(0.020, 0.014, 0.024),
    new THREE.MeshStandardMaterial({ color: "#1d2429", roughness: 0.4, metalness: 0.65 }),
  );
  const camMountBracket = new THREE.Mesh(
    new THREE.BoxGeometry(0.012, 0.014, 0.016),
    new THREE.MeshStandardMaterial({ color: "#4d5961", roughness: 0.5, metalness: 0.75 }),
  );
  camMountBracket.position.set(0, -0.011, -0.002);
  const camLens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.006, 0.006, 0.006, 16),
    new THREE.MeshBasicMaterial({ color: "#4fd1c5" }),
  );
  camLens.rotation.x = Math.PI / 2;
  camLens.position.set(0, 0, 0.013);
  handCamRig.add(camBody, camMountBracket, camLens);
  handCamRig.traverse((obj) => obj.layers.set(STUDIO_LAYER));
  handCamRig.visible = false;
  scene.add(handCamRig);
}

function updateCameraDepth(snapshot: WorkerSnapshot, cameraName: "front" | "wrist", force = false): void {
  const target = cameraTargets.get(cameraName);
  if (!target || !snapshot.cameras[cameraName]) return;
  const depthKey = `${snapshot.sessionId}:${snapshot.physicsStep}:${cameraName}`;
  const now = performance.now();
  if (!force && replayMode && isPlaying && (depthKey === lastDepthKey || now - lastDepthCaptureMs < 150)) {
    return;
  }
  lastDepthKey = depthKey;
  lastDepthCaptureMs = now;
  const cameraObject = cameraFromSnapshot(snapshot, cameraName);
  const prevOverride = scene.overrideMaterial;
  withRestoredScene(() => {
    updateGeometries(snapshot);
    signalEnabled.value = 0;
    scene.overrideMaterial = depthOnlyMaterial;
    hideGhostPool(ghostGeometries);
    hideGhostPool(policyGhostGeometries);
    hideGhostPool(inspectionGhostGeometries);
    hideAllTrajectoryArcs();
    renderer.setRenderTarget(target);
    renderer.render(scene, cameraObject);
  }, () => {
    scene.overrideMaterial = prevOverride;
    renderer.setRenderTarget(null);
    if (latest) {
      updateGeometries(latest);
      if (!isPlaying) updateAllGhosts(latest);
    }
  });
}

function renderStageBar(currentObsId?: string): void {
  if (!replayMode || !inspection) {
    lastStageBarRenderKey = "";
    stageBar.hidden = true;
    stageBar.replaceChildren();
    timelineMarkers.hidden = true;
    timelineMarkers.replaceChildren();
    return;
  }
  const key = `${inspection.replayDigest}:${currentObsId ?? ""}:${snapshots.length}`;
  if (key === lastStageBarRenderKey) return;
  lastStageBarRenderKey = key;
  const anchors = buildStageAnchors(inspection, snapshots as ReplayObservation[]);
  if (anchors.length === 0) {
    stageBar.hidden = true;
    stageBar.replaceChildren();
    timelineMarkers.hidden = true;
    timelineMarkers.replaceChildren();
    return;
  }
  stageBar.hidden = false;
  stageBar.replaceChildren(...anchors.map((anchor) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `stage-pill${anchor.obsId === currentObsId ? " is-active" : ""}`;
    const indexEl = document.createElement("em");
    indexEl.textContent = anchor.indexLabel;
    const labelEl = document.createElement("span");
    labelEl.textContent = anchor.label;
    button.append(indexEl, labelEl);
    button.title = `Jump to ${anchor.label.toLowerCase()} (${anchor.simTime.toFixed(3)} s)`;
    button.addEventListener("click", () => {
      stopForkTour();
      jumpToReplayIndex(anchor.obsIndex, "stage-pill");
    });
    return button;
  }));

  const maxIndex = Math.max(1, snapshots.length - 1);
  timelineMarkers.hidden = false;
  let prevPct = -100;
  timelineMarkers.replaceChildren(...anchors.map((anchor) => {
    const marker = document.createElement("button");
    marker.type = "button";
    marker.className = `timeline-marker${anchor.obsId === currentObsId ? " is-active" : ""}`;
    const rawPct = (anchor.obsIndex / maxIndex) * 100;
    const displayPct = Math.min(96, Math.max(prevPct + 9, rawPct));
    prevPct = displayPct;
    marker.style.left = `${displayPct}%`;
    marker.textContent = anchor.indexLabel;
    marker.title = `${anchor.label} (${anchor.simTime.toFixed(3)} s)`;
    marker.addEventListener("click", () => {
      stopForkTour();
      jumpToReplayIndex(anchor.obsIndex, "timeline-marker");
    });
    return marker;
  }));
}

function renderForkHud(snapshot: WorkerSnapshot): void {
  if (!replayMode || !inspection) {
    lastForkHudRenderKey = "";
    forkHud.hidden = true;
    forkHud.replaceChildren();
    return;
  }
  const obs = snapshot as ReplayObservation;
  const ref = resolveForkReferenceObservation(snapshots as ReplayObservation[], selectedSnapshot);
  if (!ref) {
    lastForkHudRenderKey = "";
    forkHud.hidden = true;
    forkHud.replaceChildren();
    return;
  }
  const gtFuture = snapshots[Math.min(ref.index + 16, snapshots.length - 1)] as ReplayObservation | undefined;
  const entries = buildModelForkSummary(inspection, ref.obs, gtFuture);
  if (entries.length === 0) {
    lastForkHudRenderKey = "";
    forkHud.hidden = true;
    forkHud.replaceChildren();
    return;
  }
  const heatmapModel = resolvedHeatmapModelId();
  const renderKey = `${inspection.replayDigest}:${ref.obs.obsId}:${ref.exact ? "exact" : obs.obsId}:${heatmapModel}:${inspectionModel.value}`;
  if (renderKey === lastForkHudRenderKey && !forkHud.hidden) return;
  lastForkHudRenderKey = renderKey;

  const stageName = Object.entries(inspection.stages ?? {}).find(([, id]) => id === ref.obs.obsId)?.[0]?.toUpperCase() ?? "SAMPLED";
  const isBeforeFirst = !ref.exact && obs.physicsStep < ref.obs.physicsStep;
  const head = document.createElement("div");
  head.className = "fork-hud-head";
  const title = document.createElement("strong");
  title.textContent = ref.exact ? `DECISION FORK · ${stageName}` : `DECISION FORK · ${isBeforeFirst ? "NEXT" : "REF"} ${stageName}`;
  const meta = document.createElement("span");
  meta.textContent = ref.exact ? `${ref.obs.obsId} · ${ref.obs.simTime.toFixed(3)} s` : `NOW ${obs.obsId} · REF ${ref.obs.obsId}`;
  head.append(title, meta);

  const explainer = document.createElement("p");
  explainer.className = "fork-explainer";
  explainer.textContent = entries.some((entry) => entry.modelId === "retarget")
    ? "REAL-FT=real-only · RETARGET=prior sim · SIM-FT=scene-aligned (+0.53 s)."
    : "BASE=zero-shot · REAL-FT=real-only (domain gap) · SIM-FT=sim-aligned.";

  const rowsWrap = document.createElement("div");
  rowsWrap.className = "fork-rows";
  for (const entry of entries) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = `fork-row${entry.modelId === heatmapModel ? " is-heatmap-active" : ""}`;
    row.title = ref.exact
      ? `Click to project ${entry.modelId} attention heatmap onto 3D scene`
      : `Click to jump to sampled frame (${ref.obs.obsId}) and project ${entry.modelId} attention`;
    row.addEventListener("click", () => {
      stopForkTour();
      activeHeatmapModelId = entry.modelId;
      lastForkHudRenderKey = "";
      if (!ref.exact) {
        jumpToReplayIndex(ref.index, "fork-hud");
      } else if (latest && replayMode) {
        updateScene(latest, true);
      }
    });

    const top = document.createElement("div");
    top.className = "fork-row-top";
    const tag = document.createElement("span");
    tag.className = "fork-model-tag";
    const dotEl = document.createElement("i");
    dotEl.style.background = entry.color;
    tag.append(dotEl, `${entry.shortLabel} · ${entry.modelId}`);
    const metrics = document.createElement("span");
    metrics.className = "fork-metrics";
    const errText = entry.gtErrorMm !== null ? `err ${entry.gtErrorMm.toFixed(0)}mm` : (entry.wristReachMm === null ? "--" : `Δ${entry.wristReachMm.toFixed(0)}mm`);
    metrics.textContent = entry.modelId === heatmapModel ? `${errText} · 3D MAP` : errText;
    top.append(tag, metrics);

    const bar = document.createElement("div");
    bar.className = "mass-bar";
    const segments: Array<[string, number]> = [
      ["mass-seg-front", entry.mass.front],
      ["mass-seg-wrist", entry.mass.wrist],
      ["mass-seg-state", entry.mass.state],
      ["mass-seg-language", entry.mass.language],
      ["mass-seg-padding", entry.mass.padding],
    ];
    for (const [cls, share] of segments) {
      const seg = document.createElement("span");
      seg.className = cls;
      seg.style.width = `${(share * 100).toFixed(2)}%`;
      bar.append(seg);
    }

    const sub = document.createElement("div");
    sub.className = "fork-row-sub";
    const pct = (value: number) => `${Math.round(value * 100)}%`;
    sub.textContent = `F ${pct(entry.mass.front)} · W ${pct(entry.mass.wrist)} · S ${pct(entry.mass.state)} · L ${pct(entry.mass.language)}`;

    row.append(top, bar, sub);
    rowsWrap.append(row);
  }

  const legend = document.createElement("div");
  legend.className = "fork-legend";
  for (const [label, hex] of [
    ["FRONT", "#4fd1c5"],
    ["WRIST", "#60a5fa"],
    ["STATE", "#f6ad55"],
    ["LANG", "#f472b6"],
    ["PAD", "#4b5563"],
  ] as const) {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = hex;
    item.append(swatch, label);
    legend.append(item);
  }

  forkHud.classList.toggle("is-reference", !ref.exact);
  forkHud.hidden = false;
  forkHud.replaceChildren(head, explainer, rowsWrap, legend);
}

function updateScene(snapshot: WorkerSnapshot, forceCameraCapture = false): void {
  latest = snapshot;
  const hasEmbeddedImages = Boolean((snapshot as ReplayObservation).images);
  if (replayMode) {
    cameraRequestId += 1;
    if (forceCameraCapture || hasEmbeddedImages) cameraEpoch += 1;
  }
  updateGeometries(snapshot);
  updateHandCamRig(snapshot);
  updateAllGhosts(snapshot);
  if (!replayMode) {
    if (signalToggle.checked && !cameraCaptureInFlight) {
      updateCameraDepth(snapshot, signalCamera.value as "front" | "wrist");
    }
    setProjectiveSignal(snapshot, signalCamera.value as "front" | "wrist");
  } else if (!hasEmbeddedImages) {
    const needsDepth = signalToggle.checked;
    if (needsDepth && !cameraCaptureInFlight) {
      updateCameraDepth(snapshot, signalCamera.value as "front" | "wrist", forceCameraCapture);
      setProjectiveSignal(snapshot, signalCamera.value as "front" | "wrist");
    } else if (!needsDepth) {
      signalEnabled.value = 0;
    }
  }
  if (inspection) {
    const obs = snapshot as ReplayObservation;
    const heatmapModel = resolvedHeatmapModelId();
    const ref = resolveForkReferenceObservation(snapshots as ReplayObservation[], selectedSnapshot);
    const activeStageMatch = inspectionStage.querySelector(`option[value="${obs.obsId}"]`);
    inspectionStage.value = activeStageMatch ? obs.obsId : "";
    const result = obs.modelResults?.[heatmapModel] ?? ref?.obs.modelResults?.[heatmapModel];
    const refSuffix = !obs.modelResults && ref ? ` · ref ${ref.obs.obsId}` : "";
    signalLabel.textContent = result ? `attention: ${heatmapModel} · ${signalCamera.value}${refSuffix} · scale ${inspection.attentionScale[0].toPrecision(3)}–${inspection.attentionScale[1].toPrecision(3)}` : "attention: unavailable";
    inspectionLabel.textContent = result ? `mass (${heatmapModel}${refSuffix}): front ${result.mass.front.toFixed(3)} · wrist ${result.mass.wrist.toFixed(3)} · language ${result.mass.language.toFixed(3)} · state ${result.mass.state.toFixed(3)} · padding ${result.mass.padding.toFixed(3)}.` : "";
    renderStageBar(obs.obsId);
    renderForkHud(snapshot);
  } else {
    lastStageBarRenderKey = "";
    lastForkHudRenderKey = "";
    stageBar.hidden = true;
    forkHud.hidden = true;
  }
  stepLabel.textContent = `step ${snapshot.physicsStep}`;
  timeLabel.textContent = `${snapshot.simTime.toFixed(3)} s`;
  timeline.max = String(Math.max(0, snapshots.length - 1));
  timeline.value = String(selectedSnapshot);
  observationLabel.textContent = String(snapshots.length);
  sessionLabel.textContent = String(snapshot.sessionId);
  if (isRedCubePlaced(snapshot.bodies)) placedSinceSimTime ??= snapshot.simTime;
  else placedSinceSimTime = null;
  const placedDuration = placedSinceSimTime === null ? 0 : Math.max(0, snapshot.simTime - placedSinceSimTime);
  taskStatus.textContent = placedDuration >= 1
    ? "task: red cube placed and stable"
    : placedSinceSimTime !== null ? `task: placement candidate (${placedDuration.toFixed(1)}/1.0 s)` : "task: placement not detected";
  const now = performance.now();
  if (cameraFeedMode === "policy") {
    if (replayMode && hasEmbeddedImages) {
      lastAutomaticCameraCapture = now;
      void drawCameras(snapshot, { encodeJpeg: false });
    } else if (forceCameraCapture || (!isSmolVlaEnabled && !cameraCaptureInFlight && now - lastAutomaticCameraCapture >= 250)) {
      lastAutomaticCameraCapture = now;
      void drawCameras(snapshot, { encodeJpeg: false });
    }
  } else if (replayMode && hasEmbeddedImages) {
    const cameraName = signalCamera.value as "front" | "wrist";
    if (signalToggle.checked) updateCameraDepth(snapshot, cameraName);
    setProjectiveSignal(snapshot, cameraName);
    updateAllGhosts(snapshot);
  }
}

function drawCameras(snapshot: WorkerSnapshot, options: { encodeJpeg?: boolean } = {}): Promise<void> {
  const requestId = cameraRequestId;
  const epoch = cameraEpoch;
  const encodeJpeg = options.encodeJpeg ?? false;
  const capture = cameraCaptureChain.then(async () => {
    cameraCaptureInFlight = true;
    try { await renderCameras(snapshot, requestId, epoch, encodeJpeg); }
    finally { cameraCaptureInFlight = false; }
  });
  cameraCaptureChain = capture.catch((error: unknown) => { const message = error instanceof Error ? error.message : String(error); trace("camera.error", { message, physicsStep: snapshot.physicsStep, requestId }); addLog(`camera readback: ${message}`); });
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

async function renderCameras(snapshot: WorkerSnapshot, requestId: number, epoch: number, encodeJpeg = false): Promise<void> {
  try {
    const replayImages = (snapshot as ReplayObservation).images;
    if (replayMode && (epoch !== cameraEpoch || (replayImages && (requestId !== cameraRequestId || latest !== snapshot)))) {
      staleCameraRequests += 1;
      if (staleCameraRequests === 1 || staleCameraRequests % 30 === 0) trace("camera.stale", { count: staleCameraRequests, physicsStep: snapshot.physicsStep, requestId });
      return;
    }
    if (replayMode && replayImages) {
      const images = await Promise.all((["front", "wrist"] as const).map(async (name) => {
        const image = new Image();
        image.src = replayImages[name];
        await image.decode();
        return image;
      }));
      if (!replayMode || epoch !== cameraEpoch || requestId !== cameraRequestId || latest !== snapshot) return;
      const cameraName = signalCamera.value as "front" | "wrist";
      if (signalToggle.checked) updateCameraDepth(snapshot, cameraName);
      for (const [index, name] of (["front", "wrist"] as const).entries()) document.querySelector<HTMLCanvasElement>(`#${name}-camera`)!.getContext("2d")!.drawImage(images[index], 0, 0, 640, 480);
      setProjectiveSignal(snapshot, cameraName);
      trace("camera.embedded_ready", { obsId: (snapshot as ReplayObservation).obsId, camera: cameraName, model: inspectionModel.value, physicsStep: snapshot.physicsStep, requestId });
      updateAllGhosts(snapshot);
      return;
    }
    let hasRealCameraImages = true;
    const backend = renderer.backend as typeof renderer.backend & { isWebGLBackend?: boolean };
    const flipVertical = Boolean(backend.isWebGLBackend);
    const stagedCanvases = replayMode ? new Map((["front", "wrist"] as const).map((name) => { const canvas = document.createElement("canvas"); canvas.width = 640; canvas.height = 480; return [name, canvas] as const; })) : undefined;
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
      if (!pose) {
        hasRealCameraImages = false;
        continue;
      }
      const cameraObject = cameraFromSnapshot(snapshot, cameraName);
      const target = cameraTargets.get(cameraName)!;
      // Physics snapshots may have arrived while the other camera's pixels
      // were being read. Restore this observation before each render.
      withRestoredScene(() => {
        updateGeometries(snapshot);
        signalEnabled.value = 0;
        projectedDepthTexture.value = neutralDepthTarget.depthTexture!;
        hideGhostPool(ghostGeometries);
        hideGhostPool(policyGhostGeometries);
        hideGhostPool(inspectionGhostGeometries);
        hideAllTrajectoryArcs();
        renderer.setRenderTarget(target);
        renderer.render(scene, cameraObject);
      }, () => {
        renderer.setRenderTarget(null);
        // Readback is asynchronous. Do not leave this historical capture's
        // transforms in the presentation scene while the GPU is working.
        if (latest) {
          updateGeometries(latest);
          updateAllGhosts(latest);
        }
      });
      const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, pose.width, pose.height) as Uint8Array;
      if (replayMode && epoch !== cameraEpoch) return;
      const canvas = stagedCanvases?.get(cameraName) ?? document.querySelector<HTMLCanvasElement>(`#${canvasId}`)!;
      if (!hasVisibleCameraContent(pixels)) {
        emptyCameraReadbacks[cameraName] += 1;
        const now = performance.now();
        if (emptyCameraReadbacks[cameraName] === 1 || now - lastEmptyCameraTrace[cameraName] >= 5000) {
          trace("camera.empty_readback", { camera: cameraName, physicsStep: snapshot.physicsStep, requestId, count: emptyCameraReadbacks[cameraName] });
          lastEmptyCameraTrace[cameraName] = now;
        }
        drawCameraDiagnostic(canvas, cameraName, snapshot);
        hasRealCameraImages = false;
        continue;
      }
      const context = canvas.getContext("2d")!;
      const image = context.createImageData(pose.width, pose.height);
      copyReadbackPixelsToImageData(pixels, pose.width, pose.height, flipVertical, image.data);
      context.putImageData(image, 0, 0);
    }
    if (stagedCanvases) {
      if (!replayMode || epoch !== cameraEpoch) return;
      for (const name of ["front", "wrist"] as const) document.querySelector<HTMLCanvasElement>(`#${name}-camera`)!.getContext("2d")!.drawImage(stagedCanvases.get(name)!, 0, 0);
    }
    const imageKey = `${snapshot.sessionId}-${snapshot.physicsStep}`;
    if (encodeJpeg && hasRealCameraImages && !(snapshot as ReplayObservation).images) {
      cameraImageHistory.set(imageKey, {
        front: document.querySelector<HTMLCanvasElement>("#front-camera")!.toDataURL("image/jpeg", 0.92),
        wrist: document.querySelector<HTMLCanvasElement>("#wrist-camera")!.toDataURL("image/jpeg", 0.92),
      });
    } else if (!hasRealCameraImages) cameraImageHistory.delete(imageKey);
    if (cameraImageHistory.size > 32) cameraImageHistory.delete(cameraImageHistory.keys().next().value!);
  } finally {
    if (latest) {
      updateGeometries(latest);
      updateAllGhosts(latest);
      if (!replayMode) setProjectiveSignal(latest, signalCamera.value as "front" | "wrist");
      else if (requestId === cameraRequestId && latest === snapshot && !(snapshot as ReplayObservation).images) setProjectiveSignal(snapshot, signalCamera.value as "front" | "wrist");
    }
  }
}

function interpolatedBodyPose(
  snapshot: WorkerSnapshot,
  bodyName: string,
  nextSnapshot?: WorkerSnapshot,
  alpha = 0,
): { position: THREE.Vector3; quaternion: THREE.Quaternion } | null {
  const body = snapshot.bodies[bodyName];
  if (!body) return null;
  const position = new THREE.Vector3(body.position[0], body.position[2], -body.position[1]);
  const q = body.quaternion ?? [1, 0, 0, 0];
  const quaternion = new THREE.Quaternion(q[1], q[2], q[3], q[0]);
  quaternion.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
  const nextBody = nextSnapshot?.bodies[bodyName];
  if (nextBody && alpha > 0) {
    _tmpVecB.set(nextBody.position[0], nextBody.position[2], -nextBody.position[1]);
    position.lerp(_tmpVecB, alpha);
    const nq = nextBody.quaternion ?? q;
    _tmpQuatC.set(nq[1], nq[2], nq[3], nq[0]);
    _tmpQuatC.premultiply(AXIS_CONVERSION).multiply(AXIS_CONVERSION_INV);
    quaternion.slerp(_tmpQuatC, alpha);
  }
  return { position, quaternion };
}

function updateHandCamRig(snapshot?: WorkerSnapshot, nextSnapshot?: WorkerSnapshot, alpha = 0): void {
  const jawPose = snapshot ? interpolatedBodyPose(snapshot, "Fixed_Jaw", nextSnapshot, alpha) : null;
  if (!jawPose) {
    handCamRig.visible = false;
    return;
  }
  _tmpVecC.set(-0.010, 0.026, 0.014).applyQuaternion(jawPose.quaternion);
  handCamRig.position.copy(jawPose.position).add(_tmpVecC);
  handCamRig.quaternion.copy(jawPose.quaternion);
  handCamRig.visible = cameraFeedMode === "studio";
}

function studioCameraFromSnapshot(
  snapshot: WorkerSnapshot,
  name: "front" | "wrist",
  aspect: number,
  nextSnapshot?: WorkerSnapshot,
  alpha = 0,
): THREE.PerspectiveCamera {
  const cam = new THREE.PerspectiveCamera(name === "front" ? 48 : 52, aspect, 0.01, 20);
  cam.layers.enable(STUDIO_LAYER);
  if (name === "front") {
    // True overhead view framing the full SO-100 robot, green box, and all four cubes.
    cam.position.set(0.09, 0.68, 0.01);
    cam.up.set(0, 0, -1);
    cam.lookAt(0.09, 0.02, 0.01);
  } else {
    // Rigid 6-DoF Eye-in-Hand camera mounted flush on the wrist housing along gripper symmetry plane (x = -0.010).
    const jawPose = interpolatedBodyPose(snapshot, "Fixed_Jaw", nextSnapshot, alpha);
    if (jawPose) {
      const mountOffset = new THREE.Vector3(-0.010, 0.028, 0.022).applyQuaternion(jawPose.quaternion);
      const lookOffset = new THREE.Vector3(-0.010, -0.014, 0.140).applyQuaternion(jawPose.quaternion);
      const localUp = new THREE.Vector3(0, 1, 0).applyQuaternion(jawPose.quaternion);
      cam.up.copy(localUp);
      cam.position.copy(jawPose.position).add(mountOffset);
      cam.lookAt(jawPose.position.clone().add(lookOffset));
    } else {
      cam.position.set(0.15, 0.22, 0.15);
      cam.lookAt(0.05, 0.02, 0.0);
    }
  }
  cam.updateMatrixWorld(true);
  return cam;
}

function renderStudioPips(snapshot: WorkerSnapshot, nextSnapshot?: WorkerSnapshot, alpha = 0): boolean {
  if (cameraFeedMode !== "studio") return false;
  const vpRect = renderer.domElement.getBoundingClientRect();
  const vw = vpRect.width;
  const vh = vpRect.height;
  if (vw <= 0 || vh <= 0) return false;
  const prevSignal = signalEnabled.value;
  const prevRigVisible = handCamRig.visible;
  let renderedAny = false;
  withRestoredScene(() => {
    signalEnabled.value = 0;
    handCamRig.visible = false;
    hideGhostPool(ghostGeometries);
    hideGhostPool(policyGhostGeometries);
    hideGhostPool(inspectionGhostGeometries);
    hideAllTrajectoryArcs();
    for (const [name, canvasEl] of [["front", frontCameraCanvas], ["wrist", wristCameraCanvas]] as const) {
      const target = studioTargets.get(name);
      const quad = pipQuads.get(name);
      if (!target || !quad || !snapshot.cameras[name]) {
        if (quad) quad.visible = false;
        continue;
      }
      const cRect = canvasEl.getBoundingClientRect();
      if (cRect.width <= 1 || cRect.height <= 1) {
        quad.visible = false;
        continue;
      }
      const cam = studioCameraFromSnapshot(snapshot, name, cRect.width / cRect.height, nextSnapshot, alpha);
      renderer.setRenderTarget(target);
      renderer.render(scene, cam);
      quad.position.set(cRect.left - vpRect.left + cRect.width / 2, vh - (cRect.top - vpRect.top + cRect.height / 2), 0);
      quad.scale.set(cRect.width, cRect.height, 1);
      quad.visible = true;
      renderedAny = true;
    }
  }, () => {
    renderer.setRenderTarget(null);
    signalEnabled.value = prevSignal;
    handCamRig.visible = prevRigVisible;
    const simTime = nextSnapshot && alpha > 0
      ? snapshot.simTime + (nextSnapshot.simTime - snapshot.simTime) * alpha
      : snapshot.simTime;
    updateAllGhosts(snapshot, simTime, nextSnapshot, alpha);
  });
  if (renderedAny) {
    pipCamera.left = 0;
    pipCamera.right = vw;
    pipCamera.top = vh;
    pipCamera.bottom = 0;
    pipCamera.updateProjectionMatrix();
  }
  return renderedAny;
}

function setCameraFeedMode(mode: "studio" | "policy"): void {
  cameraFeedMode = mode;
  camModeStudioButton.classList.toggle("is-active", mode === "studio");
  camModePolicyButton.classList.toggle("is-active", mode === "policy");
  cameraDock.classList.toggle("is-studio-pip", mode === "studio");
  frontCaption.textContent = mode === "studio" ? "overhead · 60 fps" : "front (policy top) / 640 × 480";
  wristCaption.textContent = mode === "studio" ? "hand cam (rotating) · 60 fps" : "wrist (policy jaw) / 640 × 480";
  if (latest) updateHandCamRig(latest, currentInterpNext, currentInterpAlpha);
  if (mode === "studio") {
    for (const canvas of [frontCameraCanvas, wristCameraCanvas]) {
      canvas.getContext("2d")!.clearRect(0, 0, canvas.width, canvas.height);
    }
  } else if (latest) {
    cameraEpoch += 1;
    void drawCameras(latest, { encodeJpeg: false });
  }
}

async function start(): Promise<void> {
  buildScene();
  renderer = new WebGPURenderer({ antialias: true, forceWebGL: new URLSearchParams(location.search).get("backend") === "webgl" });
  await renderer.init();
  const backend = renderer.backend as typeof renderer.backend & { isWebGLBackend?: boolean };
  document.querySelector<HTMLElement>("#backend-label")!.textContent = `WebGPURenderer · ${backend.isWebGLBackend ? "WebGL2" : "WebGPU"} backend`;
  trace("renderer.ready", { backend: backend.isWebGLBackend ? "WebGL2" : "WebGPU", width: viewport.clientWidth, height: viewport.clientHeight });
  renderer.shadowMap.enabled = true;
  renderer.domElement.addEventListener("webglcontextlost", () => trace("renderer.context_lost", { backend: "WebGL2" }));
  cameraTargets.set("front", makeCameraTarget());
  cameraTargets.set("wrist", makeCameraTarget());
  studioTargets.set("front", makeCameraTarget());
  studioTargets.set("wrist", makeCameraTarget());
  const pipUv = backend.isWebGLBackend ? uv() : vec2(uv().x, oneMinus(uv().y));
  for (const name of ["front", "wrist"] as const) {
    const material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false });
    material.colorNode = texture(studioTargets.get(name)!.texture, pipUv);
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
    quad.frustumCulled = false;
    quad.visible = false;
    pipScene.add(quad);
    pipQuads.set(name, quad);
  }
  cameraDock.classList.toggle("is-studio-pip", cameraFeedMode === "studio");
  renderer.setRenderTarget(neutralDepthTarget);
  renderer.clear();
  renderer.setRenderTarget(null);
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  viewport.appendChild(renderer.domElement);
  orbit = new OrbitControls(camera, renderer.domElement);
  orbit.target.set(0.14, 0.045, 0);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.08;
  orbit.enablePan = false;
  orbit.enableZoom = false;
  orbit.minDistance = 0.38;
  orbit.maxDistance = 2;
  orbit.maxPolarAngle = Math.PI * 0.48;
  orbit.update();
  targetOrbitRadius = camera.position.distanceTo(orbit.target);
  renderer.domElement.addEventListener("wheel", (event) => {
    event.preventDefault();
    let delta = event.deltaY;
    if (event.deltaMode === WheelEvent.DOM_DELTA_LINE) delta *= 16;
    else if (event.deltaMode === WheelEvent.DOM_DELTA_PAGE) delta *= 400;
    targetOrbitRadius = Math.max(
      orbit.minDistance,
      Math.min(orbit.maxDistance, targetOrbitRadius * Math.exp(delta * 0.0011)),
    );
  }, { passive: false });
  let dragOrigin: { x: number; y: number } | null = null;
  const endViewportDrag = (): void => {
    dragOrigin = null;
    document.body.classList.remove("is-dragging-cursor");
  };
  renderer.domElement.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && (event.button === 0 || event.button === 2)) {
      dragOrigin = { x: event.clientX, y: event.clientY };
    }
  });
  window.addEventListener("pointermove", (event) => {
    if (!dragOrigin) return;
    const dx = event.clientX - dragOrigin.x;
    const dy = event.clientY - dragOrigin.y;
    if (dx * dx + dy * dy >= 4) document.body.classList.add("is-dragging-cursor");
  });
  window.addEventListener("pointerup", endViewportDrag);
  window.addEventListener("pointercancel", endViewportDrag);
  window.addEventListener("blur", endViewportDrag);
  renderer.domElement.addEventListener("lostpointercapture", endViewportDrag);
  resize();
  window.addEventListener("resize", resize);
  renderStatsStarted = performance.now();
  previousRenderTime = renderStatsStarted;
  send({ type: "reset", sessionId });
}

function resize(): void { const width = viewport.clientWidth; const height = viewport.clientHeight; camera.aspect = width / Math.max(height, 1); camera.updateProjectionMatrix(); renderer?.setSize(width, height, false); }

function renderLoop(now: number): void {
  const elapsed = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  currentInterpAlpha = 0;
  currentInterpNext = undefined;
  if (replayMode && isPlaying && snapshots.length > 0) {
    replayClock += elapsed;
    const targetTime = snapshots[0].simTime + replayClock;
    while (selectedSnapshot + 1 < snapshots.length && snapshots[selectedSnapshot + 1].simTime <= targetTime) selectedSnapshot += 1;
    if (selectedSnapshot !== replayPreviousIndex) {
      replayPreviousIndex = selectedSnapshot;
      timeline.value = String(selectedSnapshot);
      updateScene(snapshots[selectedSnapshot], false);
    }
    const nextSnapshot = snapshots[selectedSnapshot + 1];
    if (nextSnapshot && targetTime >= snapshots[selectedSnapshot].simTime) {
      const span = nextSnapshot.simTime - snapshots[selectedSnapshot].simTime;
      if (span > 0) {
        const alpha = Math.max(0, Math.min(1, (targetTime - snapshots[selectedSnapshot].simTime) / span));
        currentInterpAlpha = alpha;
        currentInterpNext = nextSnapshot;
        interpolateGeometries(snapshots[selectedSnapshot], nextSnapshot, alpha);
        updateHandCamRig(snapshots[selectedSnapshot], nextSnapshot, alpha);
      }
    }
    if (selectedSnapshot === snapshots.length - 1 && targetTime >= snapshots[selectedSnapshot].simTime) {
      isPlaying = false;
      document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
      currentInterpAlpha = 0;
      currentInterpNext = undefined;
      updateScene(snapshots[selectedSnapshot], true);
    }
  } else if (isPlaying && !replayMode && document.visibilityState === "visible") {
    send({ type: "step", elapsedSeconds: elapsed });
    if (isSmolVlaEnabled && latest && !smolVlaInFlight) {
      const controlTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ));
      if (controlTick > lastPolicyChunkStart) { lastPolicyChunkStart = controlTick; void requestSmolVlaChunk(latest, controlTick + 1); }
    } else if (!isSmolVlaEnabled && isPolicyEnabled && latest) {
      const controlTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ));
      const firstActionTick = controlTick + 1;
      if (firstActionTick > lastPolicyChunkStart) {
        lastPolicyChunkStart = firstActionTick;
        const actions = makeDemoActionChunk(latest, firstActionTick, 12);
        send({ type: "apply-action", chunk: { firstActionTick, strideTicks: 1, actions: actions.slice(0, 6) } });
        send({ type: "preview-actions", actions, firstActionTick, stepsPerAction: Math.round(500 / CONTROL_HZ), source: "deterministic-stub" });
      }
    }
  }

  maxRenderInterval = Math.max(maxRenderInterval, now - previousRenderTime);
  previousRenderTime = now;
  renderStatsCount += 1;
  if (now - renderStatsStarted >= 10_000) {
    trace("renderer.timing", { fps: Number((renderStatsCount * 1000 / (now - renderStatsStarted)).toFixed(1)), maxFrameMs: Math.round(maxRenderInterval), physicsStep: latest?.physicsStep ?? -1, simTime: latest?.simTime ?? 0, mode: replayMode ? "replay" : "live" });
    renderStatsStarted = now;
    renderStatsCount = 0;
    maxRenderInterval = 0;
  }
  if (targetOrbitRadius > 0) {
    _tmpVecA.copy(camera.position).sub(orbit.target);
    const currentRadius = _tmpVecA.length();
    if (currentRadius > 1e-6 && Math.abs(targetOrbitRadius - currentRadius) > 1e-4) {
      const zoomBlend = 1 - Math.exp(-11 * elapsed);
      const nextRadius = currentRadius + (targetOrbitRadius - currentRadius) * zoomBlend;
      _tmpVecA.multiplyScalar(nextRadius / currentRadius);
      camera.position.copy(orbit.target).add(_tmpVecA);
    }
  }
  orbit.update();
  const hasStudioPips = latest ? renderStudioPips(latest, currentInterpNext, currentInterpAlpha) : false;
  if (!hasStudioPips && replayMode && isPlaying && latest) {
    const simTime = currentInterpNext && currentInterpAlpha > 0
      ? latest.simTime + (currentInterpNext.simTime - latest.simTime) * currentInterpAlpha
      : latest.simTime;
    updateAllGhosts(latest, simTime, currentInterpNext, currentInterpAlpha);
  }
  renderer.autoClear = true;
  renderer.render(scene, camera);
  if (hasStudioPips) {
    renderer.autoClear = false;
    renderer.render(pipScene, pipCamera);
    renderer.autoClear = true;
  }
  renderXrayCallouts();
  requestAnimationFrame(renderLoop);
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
    trace("worker.ready", { count: message.meshes.length });
    addLog(message.model);
    if (!initialDemoAutoLoaded && !userTookManualAction && !replayMode) {
      initialDemoAutoLoaded = true;
      void loadReplay(async () => {
        const response = await fetch(new URL("demos/004_whitebox_inspection.json", document.baseURI));
        if (!response.ok) throw new Error(`Demo package returned HTTP ${response.status}`);
        return response.blob();
      }, "local", { silentOnError: true });
    }
  }
  if (message.type === "snapshot" && !replayMode) { snapshots.push(message); if (snapshots.length > 500) snapshots.shift(); updateScene(message); }
  if (message.type === "policy-preview") {
    policyForecast = message.snapshots;
    forecastLabel.textContent = `x-ray forecast: ${message.snapshots.length} future poses from ${message.source}`;
    if (latest) updateAllGhosts(latest);
    else updatePolicyGhosts();
    addLog(`policy preview: ${message.snapshots.length} future observations`);
  }
  if (message.type === "control-applied") addLog(`action ${message.actionIndex + 1} applied: requested tick ${message.requestedTick}, actual tick ${message.appliedTick}`);
  if (message.type === "error") { trace("worker.error", { message: message.message }); statusElement.textContent = "worker error"; addLog(message.message); }
  if (message.type === "warning") {
    workerWarningCount += 1;
    const now = performance.now();
    if (workerWarningCount === 1 || now - lastWorkerWarningTrace >= 5000) {
      trace("worker.warning", { message: message.message, count: workerWarningCount });
      lastWorkerWarningTrace = now;
      addLog(message.message);
    }
  }
};
worker.onerror = (event) => { trace("worker.crash", { message: event.message }); statusElement.textContent = "worker load error"; addLog(`worker: ${event.message}`); };

function stopForkTour(): void {
  if (forkTourTimer !== null) {
    window.clearInterval(forkTourTimer);
    forkTourTimer = null;
  }
  forkTourButton.textContent = "Fork tour";
  forkTourButton.classList.remove("is-active");
}

function startForkTour(): void {
  if (!replayMode || !inspection || snapshots.length === 0) {
    addLog("load a white-box inspection replay first to run the fork tour");
    return;
  }
  const anchors = buildStageAnchors(inspection, snapshots as ReplayObservation[]);
  if (anchors.length === 0) return;
  if (forkTourTimer !== null) {
    stopForkTour();
    return;
  }
  forkTourStep = 0;
  forkTourButton.textContent = "Stop tour";
  forkTourButton.classList.add("is-active");
  jumpToReplayIndex(anchors[0].obsIndex, "fork-tour");
  forkTourTimer = window.setInterval(() => {
    forkTourStep = (forkTourStep + 1) % anchors.length;
    jumpToReplayIndex(anchors[forkTourStep].obsIndex, "fork-tour");
  }, 2500);
}

forkTourButton.addEventListener("click", () => startForkTour());

document.querySelector<HTMLButtonElement>("#play")!.addEventListener("click", (event) => {
  stopForkTour();
  isPlaying = !isPlaying;
  trace("playback.toggled", { mode: replayMode ? "replay" : "live", outcome: isPlaying ? "playing" : "paused", physicsStep: latest?.physicsStep ?? -1 });
  const button = event.currentTarget as HTMLButtonElement;
  if (replayMode && isPlaying && selectedSnapshot === snapshots.length - 1) {
    selectedSnapshot = 0;
    replayPreviousIndex = -1;
    updateScene(snapshots[0], true);
  }
  button.textContent = isPlaying ? "Pause" : "Play";
  button.title = isPlaying ? "Pause simulation" : "Resume simulation";
  if (latest) updateAllGhosts(latest);
  if (replayMode && isPlaying) replayClock = snapshots[selectedSnapshot].simTime - snapshots[0].simTime;
  else if (replayMode && !isPlaying && latest) updateScene(latest, true);
  lastFrame = performance.now();
});
document.querySelector<HTMLButtonElement>("#step")!.addEventListener("click", () => {
  stopForkTour();
  isPlaying = false;
  document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
  if (replayMode) {
    selectedSnapshot = Math.min(selectedSnapshot + 1, snapshots.length - 1);
    replayClock = snapshots[selectedSnapshot].simTime - snapshots[0].simTime;
    replayPreviousIndex = selectedSnapshot;
    updateScene(snapshots[selectedSnapshot], true);
  } else send({ type: "advance", steps: 1 });
});
function jumpToReplayIndex(index: number, source: string): void {
  if (!replayMode || index < 0 || index >= snapshots.length) return;
  isPlaying = false;
  document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
  selectedSnapshot = index;
  replayClock = snapshots[index].simTime - snapshots[0].simTime;
  replayPreviousIndex = index;
  const obsId = (snapshots[index] as ReplayObservation).obsId;
  trace("inspection.observation_selected", { obsId, physicsStep: snapshots[index].physicsStep, source });
  updateScene(snapshots[index], true);
}

document.querySelector<HTMLButtonElement>("#reset")!.addEventListener("click", () => { stopForkTour(); userTookManualAction = true; trace("scene.reset", { physicsStep: latest?.physicsStep ?? -1 }); replayStatus.textContent = "replay: live scene"; replayLoadId += 1; cameraRequestId += 1; cameraEpoch += 1; lastForkHudRenderKey = ""; lastStageBarRenderKey = ""; inspection = undefined; activeHeatmapModelId = ""; inspectionControls.hidden = true; physicsBadge.hidden = true; forkHud.hidden = true; stageBar.hidden = true; timelineMarkers.hidden = true; timelineMarkers.replaceChildren(); inspectionLabel.textContent = ""; inspectionWarning.textContent = ""; hideGhostPool(inspectionGhostGeometries); hideGhostPool(policyGhostGeometries); hideGhostPool(ghostGeometries); hideAllTrajectoryArcs(); sessionId += 1; snapshots.length = 0; cameraImageHistory.clear(); selectedSnapshot = 0; latest = undefined; replayMode = false; isPlaying = true; isPolicyEnabled = false; policyStartTick = 0; isSmolVlaEnabled = false; lastPolicyChunkStart = -1; policyForecast = []; placedSinceSimTime = null; taskStatus.textContent = "task: placement not detected"; policyStatus.textContent = "policy: off · local SmolVLA bridge not checked"; forecastLabel.textContent = "forecast: none"; signalLabel.textContent = "signal: synthetic spatial calibration"; updateGhostLegend(); document.querySelector<HTMLButtonElement>("#play")!.textContent = "Pause"; document.querySelector<HTMLButtonElement>("#policy-toggle")!.textContent = "Start timing test"; smolVlaToggle.textContent = "Start SmolVLA"; send({ type: "reset", sessionId }); addLog(`reset session ${sessionId}`); });
document.querySelector<HTMLButtonElement>("#policy-toggle")!.addEventListener("click", (event) => {
  userTookManualAction = true;
  if (replayMode) { addLog("reset the live scene before starting policy control"); return; }
  isPolicyEnabled = !isPolicyEnabled;
  lastPolicyChunkStart = -1;
  const button = event.currentTarget as HTMLButtonElement;
  button.textContent = isPolicyEnabled ? "Stop timing test" : "Start timing test";
  policyStatus.textContent = isPolicyEnabled ? "policy: timing test · task instruction is not consumed" : "policy: off · task checkpoint not loaded";
  addLog(isPolicyEnabled ? "timing test started; no task manipulation is claimed" : "timing test stopped");
  if (isPolicyEnabled) {
    isPlaying = true;
    document.querySelector<HTMLButtonElement>("#play")!.textContent = "Pause";
    if (latest) {
      const firstActionTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ)) + 1;
      policyStartTick = firstActionTick;
      const actions = makeDemoActionChunk(latest, firstActionTick, 12);
      send({ type: "preview-actions", actions, firstActionTick, stepsPerAction: Math.round(500 / CONTROL_HZ), source: "deterministic-stub" });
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
      policyStatus.textContent = `policy: ${details.model ?? "checkpoint"} is diagnostic-only; use Start timing test for simulation motion`;
      smolVlaToggle.textContent = "SmolVLA needs task fine-tuning";
      smolVlaToggle.title = "The base checkpoint is not trained for this SO-100 task. Use a task-finetuned checkpoint to enable control.";
      addLog("SmolVLA control blocked: this checkpoint is not task-finetuned; timing test remains available");
      return;
    }
  } catch (error) {
    policyStatus.textContent = "policy: SmolVLA bridge unavailable";
    addLog(`SmolVLA health check: ${error instanceof Error ? error.message : String(error)}`);
    return;
  }
  isPolicyEnabled = false; isSmolVlaEnabled = true; lastPolicyChunkStart = -1; smolVlaToggle.textContent = "Stop SmolVLA"; document.querySelector<HTMLButtonElement>("#policy-toggle")!.textContent = "Start timing test"; policyStatus.textContent = "policy: SmolVLA bridge connected · waiting for action"; addLog(`SmolVLA started: ${taskInstruction.value}`);
});
document.querySelector<HTMLButtonElement>("#policy-preview")!.addEventListener("click", () => {
  if (!latest) return;
  policyGhostToggle.checked = true;
  const firstActionTick = Math.floor(latest.physicsStep / (500 / CONTROL_HZ)) + 1;
  if (!isPolicyEnabled) policyStartTick = firstActionTick;
  const actions = makeDemoActionChunk(latest, firstActionTick, 12);
  send({ type: "preview-actions", actions, firstActionTick, stepsPerAction: Math.round(500 / CONTROL_HZ), source: "deterministic-stub" });
});
document.querySelector<HTMLButtonElement>("#record")!.addEventListener("click", async () => {
  if (!latest) return;
  const captured = latest;
  await drawCameras(captured, { encodeJpeg: true });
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
async function loadReplay(
  read: () => Promise<Blob>,
  source: "file" | "local",
  options: { initialStage?: "approach" | "grasp" | "lift" | "release"; silentOnError?: boolean } = {},
): Promise<void> {
  const loadId = ++replayLoadId;
  stopForkTour();
  const started = performance.now();
  replayStatus.textContent = "replay: reading file…";
  trace("replay.load_started", { mode: source, requestId: loadId });
  try {
    const file = await read();
    if (loadId !== replayLoadId) { trace("replay.load_superseded", { requestId: loadId }); return; }
    if (file.size > 200 * 1024 * 1024) throw new Error("Replay package exceeds the 200 MB limit");
    trace("replay.file_read", { requestId: loadId, size: file.size, mode: source });
    replayStatus.textContent = "replay: validating data and camera images…";
    const episode = validateReplayEpisode(JSON.parse(await file.text()));
    trace("replay.schema_valid", { requestId: loadId, count: episode.observations.length, hasInspection: Boolean(episode.inspection), imageCount: episode.observations.filter((observation) => observation.images).length });
    await validateInspectionImages(episode);
    if (loadId !== replayLoadId) { trace("replay.load_superseded", { requestId: loadId }); return; }
    cameraRequestId += 1;
    cameraEpoch += 1;
    lastSignalKey = "";
    lastDepthKey = "";
    lastForkHudRenderKey = "";
    lastStageBarRenderKey = "";
    inspection = episode.inspection;
    inspectionWarning.textContent = inspection && !inspection.physicalValidation ? "Contact penetration was not validated for this replay." : "";
    inspectionControls.hidden = !inspection;
    if (inspection?.physicalValidation) {
      const p = inspection.physicalValidation;
      const worstMm = (Math.max(p.maxJawCubePenetrationM, p.maxCubeTablePenetrationM) * 1000).toFixed(2);
      physicsBadge.textContent = `VERIFIED PHYSICS · MAX PENETRATION ${worstMm} MM (<= ${(p.maxAllowedPenetrationM * 1000).toFixed(1)} MM) · ${inspection.models.length} MODELS`;
      physicsBadge.hidden = false;
    } else {
      physicsBadge.hidden = true;
    }
    const modelOptions: HTMLOptionElement[] = [];
    if (inspection && inspection.models.length > 1) {
      const compareOption = document.createElement("option");
      compareOption.value = COMPARE_ALL_MODELS;
      compareOption.textContent = `Compare all (${inspection.models.length} models)`;
      modelOptions.push(compareOption);
    }
    for (const model of inspection?.models ?? []) {
      const option = document.createElement("option");
      option.value = model.modelId;
      option.textContent = model.modelId;
      modelOptions.push(option);
    }
    inspectionModel.replaceChildren(...modelOptions);
    if (inspection && inspection.models.length > 1) {
      inspectionModel.value = COMPARE_ALL_MODELS;
    }
    activeHeatmapModelId = inspection?.models.find((m) => m.modelId === "sim001000")?.modelId
      ?? inspection?.models[inspection.models.length - 1]?.modelId
      ?? "";
    const placeholder = document.createElement("option"); placeholder.value = ""; placeholder.textContent = "Custom timeline scrub";
    const anchors = buildStageAnchors(inspection, episode.observations);
    const stageOptions = anchors.map((anchor) => {
      const option = document.createElement("option");
      option.value = anchor.obsId;
      option.textContent = `${anchor.indexLabel} ${anchor.label.toLowerCase()} · ${anchor.simTime.toFixed(3)} s`;
      return option;
    });
    inspectionStage.replaceChildren(placeholder, ...stageOptions);
    inspectionLabel.textContent = "";
    snapshots.length = 0;
    cameraImageHistory.clear();
    snapshots.push(...episode.observations);
    let initialIndex = 0;
    if (options.initialStage && inspection?.stages?.[options.initialStage]) {
      const stageObsId = inspection.stages[options.initialStage];
      const found = snapshots.findIndex((snapshot) => (snapshot as ReplayObservation).obsId === stageObsId);
      if (found >= 0) initialIndex = found;
    }
    selectedSnapshot = initialIndex;
    replayMode = true;
    replayClock = snapshots[initialIndex].simTime - snapshots[0].simTime;
    replayPreviousIndex = initialIndex;
    isPlaying = false;
    document.querySelector<HTMLButtonElement>("#play")!.textContent = "Play";
    signalLabel.textContent = "signal: synthetic spatial calibration · replay package";
    updateScene(snapshots[initialIndex], true);
    replayStatus.textContent = `replay: loaded · ${snapshots.length} observations · paused`;
    trace("replay.load_succeeded", { requestId: loadId, count: snapshots.length, hasInspection: Boolean(inspection), durationMs: Math.round(performance.now() - started) });
    addLog(`loaded replay ${episode.episodeId} (${snapshots.length} observations)`);
  } catch (error) {
    if (loadId === replayLoadId) {
      const message = error instanceof Error ? error.message : String(error);
      if (options.silentOnError) {
        replayStatus.textContent = "replay: live scene";
        trace("replay.autoload_skipped", { requestId: loadId, message });
      } else {
        replayStatus.textContent = `replay: load failed · ${message}`;
        trace("replay.load_failed", { requestId: loadId, mode: source, message, durationMs: Math.round(performance.now() - started) });
        addLog(`replay rejected: ${message}`);
      }
    }
  }
}
document.querySelector<HTMLButtonElement>("#load-replay")!.addEventListener("click", () => {
  stopForkTour();
  userTookManualAction = true;
  replayFile.value = "";
  replayStatus.textContent = "replay: choose a JSON file…";
  trace("replay.file_picker_opened");
  replayFile.click();
});
replayFile.addEventListener("cancel", () => { replayStatus.textContent = "replay: file selection canceled"; trace("replay.file_picker_canceled"); });
replayFile.addEventListener("change", () => {
  const file = replayFile.files?.[0];
  replayFile.value = "";
  if (!file) { trace("replay.file_missing"); return; }
  void loadReplay(async () => file, "file");
});
localDemoButton.addEventListener("click", () => {
  userTookManualAction = true;
  void loadReplay(async () => {
    const primary = await fetch(new URL("demos/004_whitebox_inspection.json", document.baseURI));
    if (primary.ok) return primary.blob();
    const fallback = await fetch(new URL("gitignore/004_whitebox_inspection.json", document.baseURI));
    if (!fallback.ok) throw new Error(`Local diagnostic package returned HTTP ${fallback.status}`);
    return fallback.blob();
  }, "local", { initialStage: "approach" });
});
timeline.addEventListener("input", () => { stopForkTour(); selectedSnapshot = Number(timeline.value); const snapshot = snapshots[selectedSnapshot]; if (snapshot) { if (replayMode) { replayClock = snapshot.simTime - snapshots[0].simTime; replayPreviousIndex = selectedSnapshot; } updateScene(snapshot, true); } });
signalToggle.addEventListener("change", () => { if (latest) { if (replayMode) updateScene(latest, true); else setProjectiveSignal(latest, signalCamera.value as "front" | "wrist"); } });
signalCamera.addEventListener("change", () => { trace("inspection.camera_changed", { camera: signalCamera.value, physicsStep: latest?.physicsStep ?? -1 }); if (latest) { if (replayMode) updateScene(latest, true); else { setProjectiveSignal(latest, signalCamera.value as "front" | "wrist"); void drawCameras(latest); } } });
inspectionModel.addEventListener("change", () => {
  if (inspectionModel.value !== COMPARE_ALL_MODELS) activeHeatmapModelId = inspectionModel.value;
  trace("inspection.model_changed", { model: inspectionModel.value, physicsStep: latest?.physicsStep ?? -1 });
  if (latest && replayMode) updateScene(latest, true);
});
inspectionStage.addEventListener("change", () => {
  const index = snapshots.findIndex((snapshot) => (snapshot as ReplayObservation).obsId === inspectionStage.value);
  jumpToReplayIndex(index, "select");
});
camModeStudioButton.addEventListener("click", () => setCameraFeedMode("studio"));
camModePolicyButton.addEventListener("click", () => setCameraFeedMode("policy"));
inspectionPoses.addEventListener("change", () => {
  ghostToggle.checked = inspectionPoses.checked;
  policyGhostToggle.checked = inspectionPoses.checked;
  if (latest) updateAllGhosts(latest);
});
ghostToggle.addEventListener("change", () => { if (latest) updateAllGhosts(latest); });
policyGhostToggle.addEventListener("change", () => { if (latest) updateAllGhosts(latest); else updatePolicyGhosts(); });

void start().then(() => requestAnimationFrame(renderLoop)).catch((error: unknown) => { const message = error instanceof Error ? error.message : String(error); trace("renderer.error", { message }); statusElement.textContent = "renderer error"; addLog(message); });
