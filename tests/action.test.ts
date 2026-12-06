import assert from "node:assert/strict";
import test from "node:test";
import { toSo100Controls } from "../src/action.ts";

test("converts five SO-100 joint angles and 0-100 gripper opening to actuator radians", () => {
  const controls = toSo100Controls([0, -60, 60, 35, 0, 30]);

  assert.deepEqual(controls.slice(0, 5), [0, -Math.PI / 3, Math.PI / 3, 35 * Math.PI / 180, 0]);
  assert.ok(Math.abs(controls[5] - (-0.174 + 0.3 * (1.75 + 0.174))) < 1e-12);
});

test("clamps arm and gripper targets to SO-100 Menagerie ranges", () => {
  const controls = toSo100Controls([720, -720, 720, -720, 720, 120]);

  assert.deepEqual(controls, [1.91986, -3.32, 3.14, -1.65806, 2.79, 1.75]);
});

test("maps gripper endpoints from percent to the exact actuator limits", () => {
  assert.equal(toSo100Controls([0, 0, 0, 0, 0, 0])[5], -0.174);
  assert.equal(toSo100Controls([0, 0, 0, 0, 0, 100])[5], 1.75);
});

test("rejects malformed action dimensions and non-finite targets", () => {
  assert.throws(() => toSo100Controls([0, 0]), RangeError);
  assert.throws(() => toSo100Controls([0, 0, 0, 0, 0, Number.NaN]), RangeError);
});
