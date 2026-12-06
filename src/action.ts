export const SO100_JOINT_ORDER = [
  "Rotation",
  "Pitch",
  "Elbow",
  "Wrist_Pitch",
  "Wrist_Roll",
  "Jaw",
] as const;

const ARM_LIMITS = [
  [-1.91986, 1.91986],
  [-3.32, 0.174],
  [-0.174, 3.14],
  [-1.65806, 1.65806],
  [-2.79, 2.79],
] as const;

const GRIPPER_LIMITS = [-0.174, 1.75] as const;

function clamp(value: number, [minimum, maximum]: readonly [number, number]): number {
  return Math.max(minimum, Math.min(maximum, value));
}

export function toSo100Controls(action: readonly number[]): number[] {
  if (action.length !== SO100_JOINT_ORDER.length) {
    throw new RangeError(`SO-100 actions must have six values, got ${action.length}`);
  }
  if (action.some((value) => !Number.isFinite(value))) {
    throw new RangeError("SO-100 actions must contain only finite numbers");
  }

  const armTargets = action.slice(0, 5).map((degrees, index) =>
    clamp(degrees * Math.PI / 180, ARM_LIMITS[index]),
  );
  const gripperTarget = clamp(GRIPPER_LIMITS[0] + (action[5] / 100) * (GRIPPER_LIMITS[1] - GRIPPER_LIMITS[0]), GRIPPER_LIMITS);
  return [...armTargets, gripperTarget];
}
