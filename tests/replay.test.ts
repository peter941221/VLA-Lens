import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { validateInspectionImages, validateReplayEpisode } from "../src/replay.ts";

const camera = { position: [0, 0, 0], rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], fovy: 60, width: 640 as const, height: 480 as const };
const base = { sessionId: 1, simTime: 0, qpos: [0], bodies: {}, cameras: { front: camera, wrist: camera }, geomPoses: [], joints: {} };
const metadata = { source: { model: "test", engine: "MuJoCo", physicsTimestepSeconds: 0.002 }, coordinateConvention: "mujoco-z-up / three-y-up", actionConvention: { order: [], armUnits: "radians", gripperUnits: "normalized" } };

test("accepts an ordered replay package", () => {
  const episode = validateReplayEpisode({ ...metadata, schemaVersion: 1, episodeId: "demo", observations: [{ ...base, obsId: "1-0", physicsStep: 0 }, { ...base, obsId: "1-2", physicsStep: 2 }] });
  assert.equal(episode.observations.length, 2);
});

test("rejects missing cameras and non-monotonic steps", () => {
  assert.throws(() => validateReplayEpisode({ ...metadata, schemaVersion: 1, episodeId: "demo", observations: [{ ...base, obsId: "1-1", physicsStep: 1, cameras: { front: camera } }] }), /front and wrist/);
  assert.throws(() => validateReplayEpisode({ ...metadata, schemaVersion: 1, episodeId: "demo", observations: [{ ...base, obsId: "1-2", physicsStep: 2 }, { ...base, obsId: "1-1", physicsStep: 1 }] }), /strictly increasing/);
  assert.throws(() => validateReplayEpisode({ ...metadata, schemaVersion: 1, episodeId: "demo", observations: [{ ...base, obsId: "1-1", physicsStep: 1, qpos: [] }] }), /observation metadata/);
});

function inspectionEpisode() {
  const hash = "a".repeat(64);
  const signal = { width: 8, height: 6, origin: "top-left", values: Array(48).fill(0.005), paddingMass: 0.01 };
  const result = {
    inputImageDigests: { front: hash, wrist: hash }, noiseDigest: hash,
    attention: { phase: "expert-cross-attention-denoising", layers: [1, 3, 5, 7, 9, 11, 13, 15], denoiseSteps: [7, 8, 9], actionIndices: Array.from({ length: 16 }, (_, i) => i), tokenSpans: { front: [0, 64], wrist: [64, 128], language: [128, 129], state: [129, 130] }, prefixValidMask: Array(130).fill(true) },
    signals: { front: signal, wrist: { ...signal, values: [...signal.values] } },
    mass: { front: 0.24, wrist: 0.24, language: 0.25, state: 0.25, padding: 0.02 }, actions: Array.from({ length: 16 }, () => Array(6).fill(0)),
    targetPoses: [0, 7, 15].map((actionIndex) => ({ actionIndex, robotGeomTransforms: [{ id: 0, position: [0, 0, 0], quaternion: [1, 0, 0, 0] }] })),
  };
  return { ...metadata, schemaVersion: 1, episodeId: "demo", inspection: { sceneDigest: hash, replayDigest: hash, engineVersion: "MuJoCo", controlHz: 30, controlPhase: "tick", task: "task", imageEncoding: "jpeg", attentionScale: [0, 0.01], actionOrder: ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"], actionUnits: ["degrees", "degrees", "degrees", "degrees", "degrees", "percent"], models: [{ modelId: "one", weightDigest: hash, processorDigest: hash, lerobotRevision: "revision" }] }, observations: [{ ...base, obsId: "1-0", physicsStep: 0, geomPoses: [{ id: 0, type: 1, meshId: -1, bodyName: "Base", position: [0, 0, 0], quaternion: [1, 0, 0, 0], size: [1, 1, 1], rgba: [1, 1, 1, 1] }], images: { front: "data:image/jpeg;base64,AA==", wrist: "data:image/jpeg;base64,AA==" }, modelResults: { one: result } }] };
}

test("accepts inspection frames and unsampled observations", () => {
  const episode = inspectionEpisode();
  episode.observations.push({ ...episode.observations[0], obsId: "1-1", physicsStep: 1, modelResults: undefined as never });
  assert.equal(validateReplayEpisode(episode).observations.length, 2);
});

test("rejects inconsistent inspection data", () => {
  const duplicate = inspectionEpisode();
  duplicate.inspection.models.push(duplicate.inspection.models[0]);
  assert.throws(() => validateReplayEpisode(duplicate), /model registry/);
  const missing = inspectionEpisode();
  missing.observations[0].modelResults = {} as never;
  assert.throws(() => validateReplayEpisode(missing), /all models/);
  const mass = inspectionEpisode();
  mass.observations[0].modelResults.one.signals.front.values[0] = 0.1;
  assert.throws(() => validateReplayEpisode(mass), /grid mass/);
  const geometry = inspectionEpisode();
  geometry.observations[0].modelResults.one.targetPoses[0].robotGeomTransforms[0].id = 99;
  assert.throws(() => validateReplayEpisode(geometry), /unknown geometry/);
  const action = inspectionEpisode();
  action.observations[0].modelResults.one.actions[0].pop();
  assert.throws(() => validateReplayEpisode(action), /action must contain/);
  const penetration = inspectionEpisode();
  Object.assign(penetration.inspection, { physicalValidation: { maxJawCubePenetrationM: 0.017, maxCubeTablePenetrationM: 0.001, maxAllowedPenetrationM: 0.003 } });
  assert.throws(() => validateReplayEpisode(penetration), /penetration validation/);
});

test("checks that diagnosed image bytes match every model digest and dimensions", async () => {
  const episode = inspectionEpisode();
  const hash = createHash("sha256").update(Buffer.from([0])).digest("hex");
  episode.observations[0].modelResults.one.inputImageDigests = { front: hash, wrist: hash };
  const previous = globalThis.createImageBitmap;
  try {
    globalThis.createImageBitmap = (async () => ({ width: 640, height: 480, close() {} })) as typeof createImageBitmap;
    await validateInspectionImages(validateReplayEpisode(episode));
    episode.observations[0].modelResults.one.inputImageDigests.front = "b".repeat(64);
    await assert.rejects(validateInspectionImages(validateReplayEpisode(episode)), /digest mismatch/);
    episode.observations[0].modelResults.one.inputImageDigests.front = hash;
    globalThis.createImageBitmap = (async () => ({ width: 1, height: 1, close() {} })) as typeof createImageBitmap;
    await assert.rejects(validateInspectionImages(validateReplayEpisode(episode)), /dimensions/);
  } finally { globalThis.createImageBitmap = previous; }
});
