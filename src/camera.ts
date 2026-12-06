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
