import assert from "node:assert/strict";
import test from "node:test";
import { attentionTextureBytes } from "../src/attention.ts";

test("converts four distinct top-origin corners into texture row order using the shared scale", () => {
  const bytes = attentionTextureBytes([0.2, 1, 0.55, 0.8], 2, 2, 0, 1);
  assert.deepEqual(Array.from(bytes.filter((_, index) => index % 4 === 0)), [140, 204, 51, 255]);
  assert.deepEqual(Array.from(bytes.filter((_, index) => index % 4 === 3)), [255, 255, 255, 255]);
});

test("rejects malformed grids and invalid scale ranges", () => {
  assert.throws(() => attentionTextureBytes([1], 2, 2, 0, 1), /Invalid/);
  assert.throws(() => attentionTextureBytes([NaN], 1, 1, 0, 1), /Invalid/);
  assert.throws(() => attentionTextureBytes([1], 1, 1, 1, 1), /Invalid/);
});
