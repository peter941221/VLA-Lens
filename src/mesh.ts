// MuJoCo's compiled geom pose already includes mesh_pos and mesh_quat.
// Convert only the basis of the compiled vertices to Three.js Y-up.
export function convertMeshVertices(vertices: ArrayLike<number>): Float32Array {
  const output = new Float32Array(vertices.length);
  for (let index = 0; index < vertices.length; index += 3) {
    output[index] = vertices[index];
    output[index + 1] = vertices[index + 2];
    output[index + 2] = -vertices[index + 1];
  }
  return output;
}
