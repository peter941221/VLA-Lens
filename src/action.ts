export const SO101_JOINT_ORDER = [
  "shoulder_pan",
  "shoulder_lift",
  "elbow_flex",
  "wrist_flex",
  "wrist_roll",
  "gripper",
] as const;

const ARM_LIMITS = [
  [-1.91986, 1.91986],
  [-1.74533, 1.74533],
  [-1.69, 1.69],
  [-1.65806, 1.65806],
  [-2.74385, 2.84121],
] as const;

const GRIPPER_LIMITS = [-0.17453, 1.74533] as const;

function clamp(value: number, [minimum, maximum]: readonly [number, number]): number {
  return Math.max(minimum, Math.min(maximum, value));
}

export function toSo101Controls(action: readonly number[]): number[] {
  if (action.length !== SO101_JOINT_ORDER.length) {
    throw new RangeError(`SO-101 actions must have six values, got ${action.length}`);
  }
  if (action.some((value) => !Number.isFinite(value))) {
    throw new RangeError("SO-101 actions must contain only finite numbers");
  }

  const armTargets = action.slice(0, 5).map((degrees, index) =>
    clamp(degrees * Math.PI / 180, ARM_LIMITS[index]),
  );
  const gripperRatio = clamp(action[5] / 100, [0, 1]);
  const gripperTarget = GRIPPER_LIMITS[0] + gripperRatio * (GRIPPER_LIMITS[1] - GRIPPER_LIMITS[0]);
  return [...armTargets, gripperTarget];
}
