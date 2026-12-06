export type ProjectedPoint = { u: number; v: number; depth: number; visible: boolean };

export function projectMujocoPoint(
  point: readonly number[],
  cameraPosition: readonly number[],
  cameraRotation: readonly number[],
  width: number,
  height: number,
  verticalFovDegrees: number,
): ProjectedPoint {
  const offset = point.map((value, index) => value - cameraPosition[index]);
  const cameraX = cameraRotation[0] * offset[0] + cameraRotation[3] * offset[1] + cameraRotation[6] * offset[2];
  const cameraY = cameraRotation[1] * offset[0] + cameraRotation[4] * offset[1] + cameraRotation[7] * offset[2];
  const cameraZ = cameraRotation[2] * offset[0] + cameraRotation[5] * offset[1] + cameraRotation[8] * offset[2];
  const depth = -cameraZ;
  const focalLength = height / (2 * Math.tan(verticalFovDegrees * Math.PI / 360));
  return {
    u: (width / 2 + focalLength * cameraX / depth) / width,
    v: (height / 2 - focalLength * cameraY / depth) / height,
    depth,
    visible: depth > 0 && cameraZ <= 0 && cameraX / depth <= width / (2 * focalLength) && cameraX / depth >= -width / (2 * focalLength) && cameraY / depth <= height / (2 * focalLength) && cameraY / depth >= -height / (2 * focalLength),
  };
}

export function perspectiveDepthToMeters(depth: number, near: number, far: number): number {
  return near * far / (far - depth * (far - near));
}

export function isProjectivelyVisible(surfaceDepth: number, occluderDepth: number, toleranceMeters = 0.002): boolean {
  return surfaceDepth <= occluderDepth + toleranceMeters;
}
