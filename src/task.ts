export type BodyPosition = { position: [number, number, number] };

export type TaskBodies = {
  red_cube?: BodyPosition;
  box?: BodyPosition;
  Fixed_Jaw?: BodyPosition;
  Moving_Jaw?: BodyPosition;
};

const BOX_HALF_WIDTH = 0.049;
const CUBE_HALF_WIDTH = 0.015;
const BOX_FLOOR_TOP = 0.004;
const CONTACT_TOLERANCE = 0.001;
const RELEASE_DISTANCE = 0.05;

/**
 * A placement is valid only when the cube is fully inside the open box and its
 * center is above the box floor, and both jaws have released it. Stability is
 * handled by the simulated-time duration in the UI/runner.
 */
export function isRedCubePlaced(bodies: TaskBodies): boolean {
  const cube = bodies.red_cube?.position;
  const box = bodies.box?.position;
  const fixedJaw = bodies.Fixed_Jaw?.position;
  const movingJaw = bodies.Moving_Jaw?.position;
  if (!cube || !box || !fixedJaw || !movingJaw) return false;
  if ([...cube, ...box, ...fixedJaw, ...movingJaw].some((value) => !Number.isFinite(value))) return false;
  const isReleased = [fixedJaw, movingJaw].every((jaw) => Math.hypot(cube[0] - jaw[0], cube[1] - jaw[1], cube[2] - jaw[2]) >= RELEASE_DISTANCE);
  if (!isReleased) return false;
  return Math.abs(cube[0] - box[0]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    && Math.abs(cube[1] - box[1]) <= BOX_HALF_WIDTH - CUBE_HALF_WIDTH
    && cube[2] - CUBE_HALF_WIDTH >= BOX_FLOOR_TOP - CONTACT_TOLERANCE;
}
