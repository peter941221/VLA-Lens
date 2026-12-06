import assert from "node:assert/strict";
import test from "node:test";
import { toSo100Controls } from "../src/action.ts";

test("converts SO-100 dataset joint angles in degrees to actuator radians", () => {
  const controls = toSo100Controls([0, -60, 60, 35, 0, 30]);

  assert.deepEqual(controls.slice(0, 5), [0, -Math.PI / 3, Math.PI / 3, 35 * Math.PI / 180, 0]);
  assert.equal(controls[5], Math.PI / 6);
});

test("clamps arm and gripper targets to SO-100 Menagerie ranges", () => {
  const controls = toSo100Controls([720, -720, 720, -720, 720, 120]);

  assert.deepEqual(controls, [1.91986, -3.32, 3.14, -1.65806, 2.79, 1.75]);
});

test("rejects malformed action dimensions and non-finite targets", () => {
  assert.throws(() => toSo100Controls([0, 0]), RangeError);
  assert.throws(() => toSo100Controls([0, 0, 0, 0, 0, Number.NaN]), RangeError);
});
