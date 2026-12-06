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

export function computeDeterministicAction(snapshot: WorkerSnapshot, controlTick: number): number[] {
  const phase = controlTick * 0.18;
  const redCube = snapshot.bodies.red_cube?.position ?? [0.23, 0, 0.03];
  const targetOffset = clamp((redCube[1] - 0.02) * 90, -18, 18);
  return [
    targetOffset + Math.sin(phase) * 20,
    -52 + Math.sin(phase * 0.7) * 12,
    58 + Math.cos(phase * 0.7) * 12,
    30 + Math.sin(phase * 0.5) * 10,
    Math.cos(phase) * 24,
    35 + (Math.sin(phase * 0.4) + 1) * 20,
  ].map((value) => Number(value.toFixed(4)));
}
