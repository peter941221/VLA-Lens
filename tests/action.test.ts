import assert from "node:assert/strict";
import test from "node:test";
import { toSo101Controls } from "../src/action.ts";

test("converts upstream SO-101 joint order and gripper scale to actuator radians", () => {
  const controls = toSo101Controls([0, -60, 60, 35, 0, 30]);

  assert.deepEqual(controls.slice(0, 5), [0, -Math.PI / 3, Math.PI / 3, 35 * Math.PI / 180, 0]);
  assert.ok(Math.abs(controls[5] - 0.401428) < 1e-12);
});

test("clamps arm and gripper targets to the upstream actuator ranges", () => {
  const controls = toSo101Controls([720, -720, 720, -720, 720, 120]);

  assert.deepEqual(controls, [1.91986, -1.74533, 1.69, -1.65806, 2.84121, 1.74533]);
});

test("rejects malformed action dimensions and non-finite targets", () => {
  assert.throws(() => toSo101Controls([0, 0]), RangeError);
  assert.throws(() => toSo101Controls([0, 0, 0, 0, 0, Number.NaN]), RangeError);
});
