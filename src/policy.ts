import type { WorkerSnapshot } from "./protocol";

export type ActionChunk = { firstActionTick: number; strideTicks: number; actions: number[][] };
export type ActionSelection = { kind: "apply" | "hold" | "expired"; index: number; action: number[] };

const clamp = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));

export function selectChunkAction(chunk: ActionChunk, applyTick: number, lastAction: number[]): ActionSelection {
  if (!Number.isInteger(applyTick) || !Number.isInteger(chunk.firstActionTick) || !Number.isInteger(chunk.strideTicks) || chunk.strideTicks < 1 || chunk.actions.length === 0) {
    throw new Error("Action chunk timing metadata is invalid");
  }
  const index = Math.floor((applyTick - chunk.firstActionTick) / chunk.strideTicks);
  if (index < 0) return { kind: "hold", index, action: lastAction };
  if (index >= chunk.actions.length) return { kind: "expired", index, action: lastAction };
  const action = chunk.actions[index];
  if (!Array.isArray(action) || action.length !== 6 || action.some((value) => !Number.isFinite(value))) {
    throw new Error(`Action chunk entry ${index} must contain six finite values`);
  }
  return { kind: "apply", index, action };
}

const HOME_DEGREES = [0, -89.954, 89.954, 89.954, -89.954, 8.95] as const;

export function computeDeterministicAction(snapshot: WorkerSnapshot, controlTick: number, startTick = 0): number[] {
  const elapsedTicks = Math.max(0, controlTick - startTick);
  const progress = clamp(elapsedTicks / 24, 0, 1);
  const ramp = progress * progress * (3 - 2 * progress);
  const phase = elapsedTicks * 0.14;
  const redCube = snapshot.bodies.red_cube?.position ?? [0.2, -0.12, 0.015];
  const targetOffset = clamp((redCube[1] + 0.12) * 90, -14, 14);
  const desired = [
    targetOffset + Math.sin(phase) * 16,
    -64 + Math.sin(phase * 0.7) * 10,
    72 + Math.cos(phase * 0.7) * 10,
    60 + Math.sin(phase * 0.5) * 10,
    -90 + Math.sin(phase) * 18,
    24 + (Math.sin(phase * 0.4) + 1) * 16,
  ];
  return desired.map((target, index) => Number((HOME_DEGREES[index] + ramp * (target - HOME_DEGREES[index])).toFixed(4)));
}
