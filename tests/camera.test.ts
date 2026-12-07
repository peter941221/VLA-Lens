import assert from "node:assert/strict";
import test from "node:test";
import { getExactCameraImages, hasVisibleCameraContent } from "../src/camera.ts";
import { isRedCubePlaced } from "../src/task.ts";

test("rejects a black camera readback even when the alpha channel is opaque", () => {
  const pixels = new Uint8Array(640 * 480 * 4);
  for (let index = 3; index < pixels.length; index += 4) pixels[index] = 255;
  assert.equal(hasVisibleCameraContent(pixels), false);
});

test("accepts camera frames with enough visible RGB pixels", () => {
  const pixels = new Uint8Array(100 * 100 * 4);
  for (let index = 3; index < pixels.length; index += 4) pixels[index] = 255;
  for (let pixel = 0; pixel < 50; pixel += 1) pixels[pixel * 4] = 80;
  assert.equal(hasVisibleCameraContent(pixels), true);
});

test("rejects malformed RGBA buffers", () => {
  assert.equal(hasVisibleCameraContent(new Uint8Array([0, 0, 0])), false);
});

test("only returns the camera pair captured for the exact observation tick", () => {
  const images = new Map([
    ["3-100", { front: "old-front", wrist: "old-wrist" }],
    ["3-102", { front: "current-front", wrist: "current-wrist" }],
    ["4-102", { front: "next-session-front", wrist: "next-session-wrist" }],
  ]);

  assert.deepEqual(getExactCameraImages(images, 3, 102), images.get("3-102"));
  assert.equal(getExactCameraImages(images, 3, 101), undefined);
  assert.equal(getExactCameraImages(images, 2, 102), undefined);
});

test("requires the cube to be fully inside and above the box floor", () => {
  const releasedJaws = { Fixed_Jaw: { position: [0.4, 0.3, 0.1] as [number, number, number] }, Moving_Jaw: { position: [0.4, 0.3, 0.1] as [number, number, number] } };
  assert.equal(isRedCubePlaced({ ...releasedJaws, red_cube: { position: [0.22, 0.125, 0.02] }, box: { position: [0.22, 0.125, 0] } }), true);
  assert.equal(isRedCubePlaced({ ...releasedJaws, red_cube: { position: [0.27, 0.125, 0.02] }, box: { position: [0.22, 0.125, 0] } }), false);
  assert.equal(isRedCubePlaced({ ...releasedJaws, red_cube: { position: [0.22, 0.125, 0.01] }, box: { position: [0.22, 0.125, 0] } }), false);
  assert.equal(isRedCubePlaced({ ...releasedJaws, red_cube: { position: [0.22, 0.125, 0.0185] }, box: { position: [0.22, 0.125, 0] } }), true);
});

test("does not report placement while either jaw remains next to the cube", () => {
  assert.equal(isRedCubePlaced({
    red_cube: { position: [0.22, 0.125, 0.02] },
    box: { position: [0.22, 0.125, 0] },
    Fixed_Jaw: { position: [0.22, 0.125, 0.03] },
    Moving_Jaw: { position: [0.4, 0.3, 0.1] },
  }), false);
});
