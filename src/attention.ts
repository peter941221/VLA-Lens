/** Convert a top-origin attention grid to bottom-origin RGBA texture rows. */
export function attentionTextureBytes(values: number[], width: number, height: number, low: number, high: number): Uint8Array {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || values.length !== width * height || values.some((value) => !Number.isFinite(value)) || !Number.isFinite(low) || !Number.isFinite(high) || high <= low) throw new Error("Invalid attention texture data");
  const bytes = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row += 1) for (let col = 0; col < width; col += 1) {
    const normalized = Math.max(0, Math.min(1, (values[(height - 1 - row) * width + col] - low) / (high - low)));
    const offset = (row * width + col) * 4;
    bytes[offset] = bytes[offset + 1] = bytes[offset + 2] = Math.round(normalized * 255);
    bytes[offset + 3] = 255;
  }
  return bytes;
}
