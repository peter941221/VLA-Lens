export type BodyPosition = { position: [number, number, number] };

export type TaskBodies = {
  red_cube?: BodyPosition;
  box?: BodyPosition;
};

const BOX_HALF_WIDTH = 0.049;
const CUBE_HALF_WIDTH = 0.015;
const BOX_FLOOR_TOP = 0.004;

/**
 * A placement is valid only when the cube is fully inside the open box and its
 * center is above the box floor. This is a geometric task condition; stability
 * is handled by the consecutive observation count in the UI/runner.
 */
export function isRedCubePlaced(bodies: TaskBodies): boolean {
  const cube = bodies.red_cube?.position;
  const box = bodies.box?.position;
  if (!cube || !box || cube.some((value) => !Number.isFinite(value)) || box.some((value) => !Number.isFinite(value))) return false;
  return Math.abs(cube[0] - box[0]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    && Math.abs(cube[1] - box[1]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    && cube[2] - CUBE_HALF_WIDTH >= BOX_FLOOR_TOP;
}
