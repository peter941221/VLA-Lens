export const PHYSICS_DT = 0.002;
export const CONTROL_HZ = 30;
export const CONTROL_PERIOD_STEPS = 500 / CONTROL_HZ;
export type PolicyActionChunk = { firstActionTick: number; strideTicks: number; actions: number[][] };

export type WorkerRequest =
  | { type: "initialize"; assetBaseUrl: string }
  | { type: "reset"; sessionId: number }
  | { type: "step"; elapsedSeconds: number }
  | { type: "advance"; steps: number }
  | { type: "drag"; target: [number, number, number] | null }
  | { type: "apply-action"; chunk: PolicyActionChunk }
  | { type: "preview-actions"; actions: number[][]; firstActionTick: number; stepsPerAction: number };

export type WorkerSnapshot = {
  type: "snapshot";
  sessionId: number;
  physicsStep: number;
  simTime: number;
  qpos: number[];
  bodies: Record<string, { position: [number, number, number]; quaternion: [number, number, number, number] }>;
  cameras: Record<string, { position: [number, number, number]; rotation: number[]; fovy: number; width: 640; height: 480 }>;
  geomPoses: { id: number; type: number; meshId: number; bodyName: string; position: number[]; quaternion: number[]; size: number[]; rgba: number[] }[];
  joints: Record<string, number>;
};

export type WorkerMessage = WorkerSnapshot | {
  type: "ready";
  sessionId: number;
  model: string;
  meshes: { id: number; positions: Float32Array; indices: Uint32Array }[];
} | { type: "policy-preview"; snapshots: WorkerSnapshot[]; firstActionTick: number; source: string } | { type: "control-applied"; requestedTick: number; appliedTick: number; actionIndex: number } | { type: "error" | "warning"; message: string };
