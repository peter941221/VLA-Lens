export function hasVisibleCameraContent(pixels: Uint8Array): boolean {
  if (pixels.length === 0 || pixels.length % 4 !== 0) return false;
  const pixelCount = pixels.length / 4;
  const requiredVisiblePixels = Math.max(24, Math.floor(pixelCount * 0.002));
  let visiblePixels = 0;
  for (let index = 0; index < pixels.length; index += 4) {
    if (pixels[index] > 12 || pixels[index + 1] > 12 || pixels[index + 2] > 12) visiblePixels += 1;
    if (visiblePixels >= requiredVisiblePixels) return true;
  }
  return false;
}

export function getExactCameraImages<T>(
  history: ReadonlyMap<string, T>,
  sessionId: number,
  physicsStep: number,
): T | undefined {
  return history.get(`${sessionId}-${physicsStep}`);
}
/** Keep temporary camera-pass scene mutations within one synchronous turn. */
export function withRestoredScene<T>(render: () => T, restore: () => void): T {
  try { return render(); } finally { restore(); }
}

/** Copy RGBA readback bytes into top-down canvas ImageData, flipping rows only for bottom-left origins (WebGL2). */
export function copyReadbackPixelsToImageData(
  pixels: Uint8Array,
  width: number,
  height: number,
  flipVertical: boolean,
  target: Uint8ClampedArray,
): void {
  const rowSize = width * 4;
  for (let row = 0; row < height; row += 1) {
    const sourceRow = flipVertical ? height - 1 - row : row;
    const sourceStart = sourceRow * rowSize;
    target.set(pixels.subarray(sourceStart, sourceStart + rowSize), row * rowSize);
  }
}
