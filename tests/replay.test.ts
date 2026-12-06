import assert from "node:assert/strict";
import test from "node:test";
import { validateReplayEpisode } from "../src/replay.ts";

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
