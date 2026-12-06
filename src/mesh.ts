export function transformMeshVertices(
  vertices: ArrayLike<number>,
  position: readonly number[],
  quaternion: readonly number[],
): Float32Array {
  const output = new Float32Array(vertices.length);
  const [w, x, y, z] = quaternion;
  for (let index = 0; index < vertices.length; index += 3) {
    const vx = vertices[index];
    const vy = vertices[index + 1];
    const vz = vertices[index + 2];
    const tx = 2 * (y * vz - z * vy);
    const ty = 2 * (z * vx - x * vz);
    const tz = 2 * (x * vy - y * vx);
    output[index] = vx + w * tx + y * tz - z * ty + position[0];
    output[index + 1] = vy + w * ty + z * tx - x * tz + position[1];
    output[index + 2] = vz + w * tz + x * ty - y * tx + position[2];
  }
  return output;
}
