import assert from "node:assert/strict";
import test from "node:test";
import { convertMeshVertices } from "../src/mesh.ts";

test("converts asymmetric MuJoCo mesh vertices into Three.js axes", () => {
  const result = convertMeshVertices([1, 2, 3, -4, 5, -6]);
  assert.deepEqual(Array.from(result), [1, 3, -2, -4, -6, -5]);
});
