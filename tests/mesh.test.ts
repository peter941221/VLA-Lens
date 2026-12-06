import assert from "node:assert/strict";
import test from "node:test";
import { transformMeshVertices } from "../src/mesh.ts";

test("applies MuJoCo mesh rotation and offset to local vertices", () => {
  const half = Math.sqrt(0.5);
  const result = transformMeshVertices([1, 0, 0], [1, 2, 3], [half, 0, 0, half]);

  assert.ok(Math.abs(result[0] - 1) < 1e-6);
  assert.ok(Math.abs(result[1] - 3) < 1e-6);
  assert.equal(result[2], 3);
});
