import loadMujoco from "@mujoco/mujoco";
import { toSo101Controls } from "./action";
import { transformMeshVertices } from "./mesh";
import { selectChunkAction } from "./policy";
import { CONTROL_HZ, PHYSICS_DT, type PolicyActionChunk, type WorkerMessage, type WorkerRequest, type WorkerSnapshot } from "./protocol";

let sessionId = 0;
let physicsStep = 0;
let model: any;
let data: any;
let mujoco: any;
let dragTarget: [number, number, number] | null = null;
let lastAction = toSo101Controls([0, -60, 60, 35, 0, 30]);
let lastPolicyValues = [0, -60, 60, 35, 0, 30];
let timeBudget = 0;
let pendingSessionId: number | null = null;
let pendingChunk: PolicyActionChunk | null = null;
let lastAppliedChunkIndex = -1;
self.addEventListener("error", (event) => {
  send({ type: "error", message: `Worker runtime error: ${event.message}` });
});
const bodyNames = ["red_cube", "green_cube", "blue_cube", "yellow_cube", "box", "base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper"];
const jointNames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
const fixtureAssetFiles = [
  "assembled_scene.xml", "textures/wood.png",
  "robotstudio_so101/assets/base_motor_holder_so101_v1.stl", "robotstudio_so101/assets/base_so101_v2.stl",
  "robotstudio_so101/assets/motor_holder_so101_base_v1.stl", "robotstudio_so101/assets/motor_holder_so101_wrist_v1.stl",
  "robotstudio_so101/assets/moving_jaw_so101_gripper_part0_v1.stl", "robotstudio_so101/assets/moving_jaw_so101_gripper_part1_v1.stl",
  "robotstudio_so101/assets/moving_jaw_so101_gripper_v1.stl", "robotstudio_so101/assets/moving_jaw_so101_v1.stl",
  "robotstudio_so101/assets/rotation_pitch_so101_v1.stl", "robotstudio_so101/assets/sts3215_03a_no_horn_v1.stl",
  "robotstudio_so101/assets/sts3215_03a_v1.stl", "robotstudio_so101/assets/under_arm_so101_v1.stl",
  "robotstudio_so101/assets/upper_arm_so101_v1.stl", "robotstudio_so101/assets/waveshare_mounting_plate_so101_v2.stl",
  "robotstudio_so101/assets/wrist_roll_follower_so101_camera_mount.stl", "robotstudio_so101/assets/wrist_roll_follower_so101_gripper_part0_v1.stl",
  "robotstudio_so101/assets/wrist_roll_follower_so101_gripper_v1.stl", "robotstudio_so101/assets/wrist_roll_follower_so101_v1.stl",
  "robotstudio_so101/assets/wrist_roll_pitch_so101_v2.stl",
];

function tuple(source: ArrayLike<number>): number[] { return Array.from(source); }

function assertReferences(): void {
  const required = [
    ...["red_cube", "green_cube", "blue_cube", "yellow_cube"].map((name) => [mujoco.mjtObj.mjOBJ_BODY.value, name] as const),
    ...jointNames.map((name) => [mujoco.mjtObj.mjOBJ_JOINT.value, name] as const),
    [mujoco.mjtObj.mjOBJ_CAMERA.value, "front"], [mujoco.mjtObj.mjOBJ_CAMERA.value, "wrist_cam"],
  ];
  for (const [kind, name] of required) if (mujoco.mj_name2id(model, kind, name) < 0) throw new Error(`Fixture model is missing required element: ${name}`);
}

function snapshot(sourceData: any = data, snapshotStep = physicsStep): WorkerSnapshot {
  const bodies: Record<string, any> = {};
  for (const name of bodyNames) {
    const body = sourceData.body(name);
    bodies[name] = { position: tuple(body.xpos), quaternion: tuple(body.xquat) };
  }
  const cameras: Record<string, any> = {};
  for (const name of ["front", "wrist_cam"]) {
    const camera = data.cam(name);
    const cameraKey = name === "wrist_cam" ? "wrist" : "front";
    cameras[cameraKey] = {
      position: tuple(sourceData.cam_xpos).slice(camera.id * 3, camera.id * 3 + 3),
      rotation: tuple(sourceData.cam_xmat).slice(camera.id * 9, camera.id * 9 + 9),
      fovy: Number(model.cam_fovy[camera.id]), width: 640, height: 480,
    };
  }
  const geomPoses: NonNullable<WorkerSnapshot["geomPoses"][number]>[] = Array.from({ length: model.ngeom }, (_, id) => {
    if (model.geom_group[id] >= 3) return null;
    const geom = model.geom(id);
    const materialId = Number(model.geom_matid[id]);
    const colorRgba = materialId >= 0 ? tuple(model.mat_rgba).slice(materialId * 4, materialId * 4 + 4) : tuple(geom.rgba).slice(0, 4);
    return {
      id, type: Number(model.geom_type[id]), meshId: Number(model.geom_dataid[id]),
      bodyName: model.body(geom.bodyid).name,
      position: tuple(sourceData.geom_xpos).slice(id * 3, id * 3 + 3),
      quaternion: tuple(sourceData.geom_xquat).slice(id * 4, id * 4 + 4),
      size: tuple(geom.size).slice(0, 3),
      rgba: colorRgba,
    };
  }).filter((pose: any): pose is NonNullable<WorkerSnapshot["geomPoses"][number]> => pose !== null);
  const joints = Object.fromEntries(jointNames.map((name) => {
    const joint = model.jnt(name);
    return [name, Number(sourceData.qpos[model.jnt_qposadr[joint.id]])];
  }));
  return { type: "snapshot", sessionId, physicsStep: snapshotStep, simTime: snapshotStep * PHYSICS_DT, qpos: tuple(sourceData.qpos), bodies, cameras, geomPoses, joints };
}

function send(message: WorkerMessage): void {
  if (message.type === "ready") {
    const transfer = message.meshes.flatMap((mesh) => [mesh.positions.buffer, mesh.indices.buffer]);
    (self as unknown as { postMessage(message: unknown, transfer?: Transferable[]): void }).postMessage(message, transfer as Transferable[]);
    return;
  }
  self.postMessage(message);
}

function previewActions(actions: number[][], stepsPerAction: number, firstActionTick: number): void {
  if (actions.length === 0 || actions.length > 12) throw new Error("Policy preview requires 1 to 12 actions");
  const previewData = new mujoco.MjData(model);
  const stateType = mujoco.mjtState.mjSTATE_INTEGRATION.value;
  const state = new Float64Array(mujoco.mj_stateSize(model, stateType));
  try {
    mujoco.mj_getState(model, data, state, stateType);
    mujoco.mj_setState(model, previewData, state, stateType);
    mujoco.mj_forward(model, previewData);
    const predictions: WorkerSnapshot[] = [];
    let predictedStep = physicsStep;
    for (let actionIndex = 0; actionIndex < actions.length; actionIndex += 1) {
      previewData.ctrl.set(toSo101Controls(actions[actionIndex]));
      for (let index = 0; index < Math.max(1, Math.min(34, stepsPerAction)); index += 1) {
        mujoco.mj_step(model, previewData);
        predictedStep += 1;
      }
      mujoco.mj_kinematics(model, previewData);
      mujoco.mj_camlight(model, previewData);
      predictions.push(snapshot(previewData, predictedStep));
    }
    send({ type: "policy-preview", snapshots: predictions, firstActionTick, source: "deterministic-stub" });
  } finally {
    previewData.delete();
  }
}

async function initialize(assetBaseUrl: string): Promise<void> {
  const assetBase = new URL(assetBaseUrl);
  const wasmUrl = new URL("assets/wasm/mujoco.wasm", assetBase).href;
  mujoco = await loadMujoco({ locateFile: (path: string) => path.endsWith(".wasm") ? wasmUrl : path });
  const assetRoot = new URL("assets/so101/", assetBase);
  const vfs = new mujoco.MjVFS();
  let xml = "";
  try {
    for (const file of fixtureAssetFiles) {
      const response = await fetch(new URL(file, assetRoot));
      if (!response.ok) throw new Error(`Asset request failed: ${file} (${response.status})`);
      const bytes = new Uint8Array(await response.arrayBuffer());
      if (file === "assembled_scene.xml") xml = new TextDecoder().decode(bytes);
      vfs.addBuffer(file, bytes);
    }
    model = mujoco.MjModel.from_xml_string(xml, vfs);
  } finally { vfs.delete(); }
  if (!xml) throw new Error("The assembled SO-101 MJCF asset is empty");
  data = new mujoco.MjData(model);
  assertReferences();
  mujoco.mj_forward(model, data);
  mujoco.mj_camlight(model, data);
  const meshes = Array.from({ length: model.nmesh }, (_, id) => {
    const vertexStart = model.mesh_vertadr[id] * 3;
    const vertexEnd = vertexStart + model.mesh_vertnum[id] * 3;
    const faceStart = model.mesh_faceadr[id] * 3;
    const faceEnd = faceStart + model.mesh_facenum[id] * 3;
    return {
      id,
      positions: transformMeshVertices(
        model.mesh_vert.subarray(vertexStart, vertexEnd),
        model.mesh_pos.subarray(id * 3, id * 3 + 3),
        model.mesh_quat.subarray(id * 4, id * 4 + 4),
      ),
      indices: Uint32Array.from(model.mesh_face.subarray(faceStart, faceEnd)),
    };
  });
  send({ type: "ready", sessionId, model: "SO-101 tabletop / MuJoCo WASM", meshes });
  if (pendingSessionId !== null) reset(pendingSessionId);
  else send(snapshot());
}

function reset(nextSession: number): void {
  sessionId = nextSession;
  physicsStep = 0;
  timeBudget = 0;
  dragTarget = null;
  pendingChunk = null;
  lastAppliedChunkIndex = -1;
  lastAction = toSo101Controls([0, -60, 60, 35, 0, 30]);
  lastPolicyValues = [0, -60, 60, 35, 0, 30];
  mujoco.mj_resetData(model, data);
  for (let index = 0; index < jointNames.length; index += 1) {
    const joint = model.jnt(jointNames[index]);
    data.qpos[model.jnt_qposadr[joint.id]] = lastAction[index];
  }
  data.ctrl.set(lastAction);
  mujoco.mj_forward(model, data);
  mujoco.mj_camlight(model, data);
  send(snapshot());
}

function advance(steps: number): void {
  const boundedSteps = Math.max(0, Math.min(25, steps));
  const cube = data.body("red_cube");
  for (let index = 0; index < boundedSteps; index += 1) {
    const currentTick = Math.floor(physicsStep * PHYSICS_DT * CONTROL_HZ + 1e-10);
    const upcomingTick = Math.floor((physicsStep + 1) * PHYSICS_DT * CONTROL_HZ + 1e-10);
    if (pendingChunk && upcomingTick > currentTick) {
      const selection = selectChunkAction(pendingChunk, upcomingTick, lastPolicyValues);
      if (selection.kind === "apply" && selection.index !== lastAppliedChunkIndex) {
        lastPolicyValues = selection.action;
        lastAction = toSo101Controls(selection.action);
        lastAppliedChunkIndex = selection.index;
        data.ctrl.set(lastAction);
        send({ type: "control-applied", requestedTick: pendingChunk.firstActionTick, appliedTick: upcomingTick, actionIndex: selection.index });
      }
    }
    data.xfrc_applied.fill(0);
    if (dragTarget) {
      const force = data.xfrc_applied;
      const offset = cube.id * 6;
      force[offset] = (dragTarget[0] - cube.xpos[0]) * 30 - cube.cvel[3] * 2;
      force[offset + 1] = (dragTarget[1] - cube.xpos[1]) * 30 - cube.cvel[4] * 2;
      force[offset + 2] = (dragTarget[2] - cube.xpos[2]) * 30 - cube.cvel[5] * 2;
    }
    mujoco.mj_step(model, data);
    physicsStep += 1;
  }
  mujoco.mj_kinematics(model, data);
  mujoco.mj_camlight(model, data);
  if (boundedSteps > 0) send(snapshot());
}

function step(elapsedSeconds: number): void {
  timeBudget += elapsedSeconds;
  const steps = Math.max(0, Math.floor(timeBudget / PHYSICS_DT));
  if (steps > 25) {
    timeBudget = 0;
    advance(25);
    send({ type: "warning", message: `Physics catch-up limited to 25 steps after ${elapsedSeconds.toFixed(3)} s frame` });
    return;
  }
  timeBudget -= steps * PHYSICS_DT;
  advance(steps);
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  try {
    const request = event.data;
    if (request.type === "initialize") {
      void initialize(request.assetBaseUrl).catch((error: unknown) => send({ type: "error", message: error instanceof Error ? error.message : String(error) }));
    } else if (request.type === "reset" && model) reset(request.sessionId);
    else if (request.type === "reset") pendingSessionId = request.sessionId;
    else if (request.type === "step" && model) step(request.elapsedSeconds);
    else if (request.type === "advance" && model) advance(request.steps);
    else if (request.type === "drag") dragTarget = request.target;
    else if (request.type === "apply-action" && model) {
      const chunk = request.chunk;
      if (!Number.isInteger(chunk.firstActionTick) || !Number.isInteger(chunk.strideTicks) || chunk.firstActionTick < 0 || chunk.strideTicks < 1 || chunk.actions.length === 0 || chunk.actions.some((action) => action.length !== 6 || action.some((value) => !Number.isFinite(value)))) throw new Error("Invalid action chunk");
      pendingChunk = chunk;
      lastAppliedChunkIndex = -1;
    }
    else if (request.type === "preview-actions" && model) previewActions(request.actions, request.stepsPerAction, request.firstActionTick);
  } catch (error) { send({ type: "error", message: error instanceof Error ? error.message : String(error) }); }
};
