import assert from "node:assert/strict";
import test from "node:test";
import { isProjectivelyVisible, perspectiveDepthToMeters, projectMujocoPoint } from "../src/projection.ts";

test("projects a point through a camera with an asymmetric position", () => {
  const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const point = projectMujocoPoint([0.4, 0.2, -2], [0.1, 0.05, 0], identity, 640, 480, 60);

  assert.equal(point.visible, true);
  assert.ok(point.u > 0.5);
  assert.ok(point.v < 0.5);
  assert.equal(point.depth, 2);
});

test("rejects points behind or outside the observation camera", () => {
  const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  assert.equal(projectMujocoPoint([0, 0, 1], [0, 0, 0], identity, 640, 480, 60).visible, false);
  assert.equal(projectMujocoPoint([10, 0, -1], [0, 0, 0], identity, 640, 480, 60).visible, false);
});

test("linearizes perspective depth and hides surfaces behind nearer depth", () => {
  const surfaceMeters = perspectiveDepthToMeters(0.991, 0.05, 10);
  const occluderMeters = perspectiveDepthToMeters(0.99, 0.05, 10);

  assert.ok(surfaceMeters > occluderMeters);
  assert.equal(isProjectivelyVisible(occluderMeters, surfaceMeters), true);
  assert.equal(isProjectivelyVisible(surfaceMeters, occluderMeters), false);
  assert.equal(isProjectivelyVisible(occluderMeters + 0.001, occluderMeters), true);
});
