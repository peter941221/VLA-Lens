import assert from "node:assert/strict";
import test from "node:test";
import { buildModelForkSummary, buildStageAnchors, getModelStyle, resolveForkBracket, resolveForkReferenceObservation } from "../src/inspection.ts";
import type { ReplayInspection, ReplayObservation } from "../src/replay.ts";

const hash = "a".repeat(64);
const cam = { position: [0, 0, 0] as [number, number, number], rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1] as [number, number, number, number, number, number, number, number, number], fovy: 60, width: 640 as const, height: 480 as const };

function makeInspection(): ReplayInspection {
  return {
    sceneDigest: hash,
    replayDigest: hash,
    engineVersion: "MuJoCo 3.3.7",
    controlHz: 30,
    controlPhase: "tick",
    task: "Pick up the cube and place it in the box.",
    imageEncoding: "jpeg",
    attentionScale: [0, 0.04],
    actionOrder: ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"],
    actionUnits: ["degrees", "degrees", "degrees", "degrees", "degrees", "percent"],
    models: [
      { modelId: "base", weightDigest: hash, processorDigest: hash, lerobotRevision: "r1" },
      { modelId: "sim001000", weightDigest: hash, processorDigest: hash, lerobotRevision: "r1" },
    ],
    stages: { approach: "1-10", grasp: "1-20", lift: "1-30", release: "1-40" },
  };
}

function makeObservation(obsId: string, physicsStep: number, simTime: number, withResults = false): ReplayObservation {
  const obs: ReplayObservation = {
    type: "snapshot",
    obsId,
    sessionId: 1,
    physicsStep,
    simTime,
    qpos: [0],
    bodies: {},
    cameras: { front: cam, wrist: cam },
    joints: {},
    geomPoses: [
      { id: 10, type: 7, meshId: 1, bodyName: "Fixed_Jaw", position: [0, 0, 0], quaternion: [1, 0, 0, 0], size: [1, 1, 1], rgba: [1, 1, 1, 1] },
    ],
  };
  if (withResults) {
    const emptySignal = { width: 8 as const, height: 6 as const, origin: "top-left" as const, values: Array(48).fill(0.005), paddingMass: 0.01 };
    const makeResult = (dx: number, lang: number) => ({
      inputImageDigests: { front: hash, wrist: hash },
      noiseDigest: hash,
      attention: { phase: "expert-cross-attention-denoising", layers: [1, 3, 5, 7, 9, 11, 13, 15], denoiseSteps: [7, 8, 9], actionIndices: [0], tokenSpans: { front: [0, 64] as [number, number], wrist: [64, 128] as [number, number], language: [128, 129] as [number, number], state: [129, 130] as [number, number] }, prefixValidMask: Array(130).fill(true) },
      signals: { front: emptySignal, wrist: emptySignal },
      mass: { front: 0.24, wrist: 0.24, language: lang, state: 0.5 - lang, padding: 0.02 },
      actions: [[1, 2, 3, 4, 5, 6]],
      targetPoses: [0, 7, 15].map((actionIndex) => ({
        actionIndex,
        robotGeomTransforms: [{ id: 10, position: [actionIndex === 15 ? dx : 0, 0, 0], quaternion: [1, 0, 0, 0] }],
      })),
    });
    obs.modelResults = {
      base: makeResult(0.003, 0.40),
      sim001000: makeResult(0.045, 0.16),
    };
  }
  return obs;
}

test("builds per-model decision fork metrics including wrist displacement, GT error, and mass", () => {
  const inspection = makeInspection();
  const obs = makeObservation("1-10", 10, 1.0, true);
  const gtFuture = makeObservation("1-26", 26, 1.53, false);
  gtFuture.geomPoses[0].position = [0.05, 0, 0];
  const summary = buildModelForkSummary(inspection, obs, gtFuture);
  assert.equal(summary.length, 2);
  assert.equal(summary[0].modelId, "base");
  assert.equal(summary[0].shortLabel, "BASE");
  assert.ok(Math.abs((summary[0].wristReachMm ?? 0) - 3) < 1e-6);
  assert.ok(Math.abs((summary[0].gtErrorMm ?? 0) - 47) < 1e-6);
  assert.equal(summary[1].modelId, "sim001000");
  assert.ok(Math.abs((summary[1].wristReachMm ?? 0) - 45) < 1e-6);
  assert.ok(Math.abs((summary[1].gtErrorMm ?? 0) - 5) < 1e-6);
  assert.equal(getModelStyle("custom_ckpt", 2).shortLabel, "CUSTOM_CKPT");
});

test("resolves bracketing sampled observations for continuous 3-model ghost interpolation", () => {
  const observations = [
    makeObservation("1-0", 0, 0.0, false),
    makeObservation("1-10", 10, 1.0, true),
    makeObservation("1-20", 20, 2.0, false),
    makeObservation("1-30", 30, 3.0, true),
  ];
  const beforeFirst = resolveForkBracket(observations, 0);
  assert.equal(beforeFirst?.prev.obsId, "1-10");
  assert.equal(beforeFirst?.next.obsId, "1-10");
  assert.equal(beforeFirst?.t, 0);

  const mid = resolveForkBracket(observations, 2, 2.0);
  assert.equal(mid?.prev.obsId, "1-10");
  assert.equal(mid?.next.obsId, "1-30");
  assert.ok(Math.abs((mid?.t ?? 0) - 0.5) < 1e-6);

  const exact = resolveForkBracket(observations, 3);
  assert.equal(exact?.prev.obsId, "1-30");
  assert.equal(exact?.next.obsId, "1-30");
  assert.equal(exact?.t, 0);
});

test("maps declared inspection stages to ordered Swiss anchors", () => {
  const inspection = makeInspection();
  const observations = [
    makeObservation("1-10", 10, 0.5),
    makeObservation("1-20", 20, 1.0),
    makeObservation("1-30", 30, 1.5),
    makeObservation("1-40", 40, 2.0),
  ];
  const anchors = buildStageAnchors(inspection, observations);
  assert.deepEqual(anchors.map((a) => [a.indexLabel, a.label, a.obsIndex]), [
    ["01", "APPROACH", 0],
    ["02", "GRASP", 1],
    ["03", "LIFT", 2],
    ["04", "RELEASE", 3],
  ]);
});

test("resolves the nearest sampled observation so the fork HUD stays steady across intermediate frames", () => {
  const observations = [
    makeObservation("1-0", 0, 0.0, false),
    makeObservation("1-10", 10, 0.5, true),
    makeObservation("1-20", 20, 1.0, false),
    makeObservation("1-30", 30, 1.5, true),
  ];
  assert.deepEqual(resolveForkReferenceObservation(observations, 0), { obs: observations[1], index: 1, exact: false });
  assert.deepEqual(resolveForkReferenceObservation(observations, 1), { obs: observations[1], index: 1, exact: true });
  assert.deepEqual(resolveForkReferenceObservation(observations, 2), { obs: observations[1], index: 1, exact: false });
  assert.deepEqual(resolveForkReferenceObservation(observations, 3), { obs: observations[3], index: 3, exact: true });
  assert.equal(resolveForkReferenceObservation([makeObservation("1-0", 0, 0.0, false)], 0), null);
});
