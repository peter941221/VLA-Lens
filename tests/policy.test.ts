import assert from "node:assert/strict";
import test from "node:test";
import { computeDeterministicAction, selectChunkAction } from "../src/policy.ts";

const chunk = { firstActionTick: 10, strideTicks: 2, actions: [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18]] };

test("selects the delayed action using the actual apply tick", () => {
  const selection = selectChunkAction(chunk, 14, [0, 0, 0, 0, 0, 0]);
  assert.equal(selection.kind, "apply");
  assert.equal(selection.index, 2);
  assert.deepEqual(selection.action, chunk.actions[2]);
});

test("holds the last valid action before a chunk starts or after it expires", () => {
  const lastAction = [2, 2, 2, 2, 2, 2];
  assert.deepEqual(selectChunkAction(chunk, 8, lastAction), { kind: "hold", index: -1, action: lastAction });
  assert.deepEqual(selectChunkAction(chunk, 16, lastAction), { kind: "expired", index: 3, action: lastAction });
});

test("rejects malformed action chunks instead of applying partial targets", () => {
  assert.throws(() => selectChunkAction({ ...chunk, actions: [[0, 1]] }, 10, []), /six finite values/);
  assert.throws(() => selectChunkAction({ ...chunk, strideTicks: 0 }, 10, []), /timing metadata/);
});

test("ramps deterministic timing actions smoothly from home without an initial step jump", () => {
  const snapshot = {
    type: "snapshot" as const,
    sessionId: 1,
    physicsStep: 0,
    simTime: 0,
    qpos: [],
    bodies: { red_cube: { position: [0.2, -0.12, 0.015] as [number, number, number], quaternion: [1, 0, 0, 0] as [number, number, number, number] } },
    cameras: {},
    geomPoses: [],
    joints: {},
  };
  const first = computeDeterministicAction(snapshot, 10, 10);
  const next = computeDeterministicAction(snapshot, 11, 10);
  for (let index = 0; index < 6; index += 1) {
    assert.ok(Math.abs(next[index] - first[index]) < 2.0, `joint ${index} jumped too sharply on startup`);
  }
});
