import type { WorkerSnapshot } from "./protocol";

export type ReplayImageSet = { front: string; wrist: string };

export type InspectionSignal = { width: 8; height: 6; origin: "top-left"; values: number[]; paddingMass: number };
export type InspectionResult = {
  inputImageDigests: ReplayImageSet;
  noiseDigest: string;
  attention: { phase: string; layers: number[]; denoiseSteps: number[]; actionIndices: number[]; tokenSpans: Record<string, [number, number]>; prefixValidMask: boolean[] };
  signals: Record<"front" | "wrist", InspectionSignal>;
  mass: Record<"front" | "wrist" | "language" | "state" | "padding", number>;
  actions: number[][];
  targetPoses: { actionIndex: number; robotGeomTransforms: { id: number; position: number[]; quaternion: number[] }[] }[];
};
export type ReplayInspection = {
  sceneDigest: string; replayDigest: string; engineVersion: string; controlHz: number; controlPhase: string;
  task: string; imageEncoding: string; attentionScale: [number, number]; actionOrder: string[]; actionUnits: string[];
  models: { modelId: string; weightDigest: string; processorDigest: string; lerobotRevision: string }[];
  stages?: Record<"approach" | "grasp" | "lift" | "release", string>;
  physicalValidation?: { maxJawCubePenetrationM: number; maxCubeTablePenetrationM: number; maxAllowedPenetrationM: number };
};
export type ReplayObservation = WorkerSnapshot & {
  obsId: string;
  images?: ReplayImageSet;
  modelResults?: Record<string, InspectionResult>;
};

export type ReplayEpisode = {
  schemaVersion: 1;
  episodeId: string;
  source: { model: string; engine: string; physicsTimestepSeconds: number };
  coordinateConvention: string;
  actionConvention: { order: string[]; armUnits: string; gripperUnits: string };
  inspection?: ReplayInspection;
  observations: ReplayObservation[];
};

function assertFiniteArray(value: unknown, length: number, label: string): asserts value is number[] {
  if (!Array.isArray(value) || value.length !== length || value.some((entry) => typeof entry !== "number" || !Number.isFinite(entry))) {
    throw new Error(`Replay ${label} must contain ${length} finite numbers`);
  }
}

const isDigest = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const close = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-5;

function validateInspection(episode: ReplayEpisode): void {
  const inspection = episode.inspection;
  if (!inspection) {
    if (episode.observations.some((obs) => obs.modelResults !== undefined)) throw new Error("Replay model results require inspection metadata");
    return;
  }
  if (inspection.physicalValidation) {
    const physical = inspection.physicalValidation;
    if (![physical.maxJawCubePenetrationM, physical.maxCubeTablePenetrationM, physical.maxAllowedPenetrationM].every(Number.isFinite) || physical.maxJawCubePenetrationM < 0 || physical.maxCubeTablePenetrationM < 0 || physical.maxAllowedPenetrationM <= 0 || Math.max(physical.maxJawCubePenetrationM, physical.maxCubeTablePenetrationM) > physical.maxAllowedPenetrationM) throw new Error("Replay contact penetration validation is invalid");
  }
  if (!isDigest(inspection.sceneDigest) || !isDigest(inspection.replayDigest) || !inspection.engineVersion || !inspection.controlPhase || !inspection.task || inspection.imageEncoding !== "jpeg" || !Number.isFinite(inspection.controlHz) || inspection.controlHz <= 0) throw new Error("Replay inspection source metadata is invalid");
  assertFiniteArray(inspection.attentionScale, 2, "attention scale");
  if (inspection.attentionScale[0] < 0 || inspection.attentionScale[1] <= inspection.attentionScale[0]) throw new Error("Replay attention scale is invalid");
  const order = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"];
  if (JSON.stringify(inspection.actionOrder) !== JSON.stringify(order) || JSON.stringify(inspection.actionUnits) !== JSON.stringify(["degrees", "degrees", "degrees", "degrees", "degrees", "percent"])) throw new Error("Replay inspection action convention is invalid");
  if (!Array.isArray(inspection.models) || inspection.models.length === 0) throw new Error("Replay inspection models are required");
  const ids = new Set<string>();
  for (const model of inspection.models) {
    if (!model || typeof model.modelId !== "string" || !model.modelId || ids.has(model.modelId) || !isDigest(model.weightDigest) || !isDigest(model.processorDigest) || typeof model.lerobotRevision !== "string" || !model.lerobotRevision) throw new Error("Replay inspection model registry is invalid");
    ids.add(model.modelId);
  }
  for (const obs of episode.observations) {
    if (obs.modelResults === undefined) continue;
    if (!obs.images || !obs.modelResults || typeof obs.modelResults !== "object" || Object.keys(obs.modelResults).length !== ids.size || [...ids].some((id) => !Object.hasOwn(obs.modelResults!, id))) throw new Error("Replay diagnosed observation must include images and all models");
    const geomIds = new Set(obs.geomPoses.map((pose) => pose.id));
    let noiseDigest: string | undefined;
    for (const result of Object.values(obs.modelResults)) {
      if (!result || !isDigest(result.noiseDigest) || !isDigest(result.inputImageDigests?.front) || !isDigest(result.inputImageDigests?.wrist)) throw new Error("Replay inspection input digests are invalid");
      if (noiseDigest !== undefined && result.noiseDigest !== noiseDigest) throw new Error("Replay models must use the same observation noise");
      noiseDigest = result.noiseDigest;
      const attention = result.attention;
      if (!attention || attention.phase !== "expert-cross-attention-denoising" || JSON.stringify(attention.layers) !== JSON.stringify([1, 3, 5, 7, 9, 11, 13, 15]) || JSON.stringify(attention.denoiseSteps) !== JSON.stringify([7, 8, 9]) || JSON.stringify(attention.actionIndices) !== JSON.stringify(Array.from({ length: 16 }, (_, index) => index)) || !Array.isArray(attention.prefixValidMask) || attention.prefixValidMask.some((x) => typeof x !== "boolean")) throw new Error("Replay attention metadata is invalid");
      for (const key of ["front", "wrist", "language", "state"]) {
        const span = attention.tokenSpans?.[key];
        if (!Array.isArray(span) || span.length !== 2 || !span.every(Number.isInteger) || span[0] < 0 || span[1] <= span[0] || span[1] > attention.prefixValidMask.length) throw new Error("Replay attention token span is invalid");
      }
      const spans = attention.tokenSpans;
      if (JSON.stringify(spans.front) !== "[0,64]" || JSON.stringify(spans.wrist) !== "[64,128]" || spans.language[0] !== 128 || spans.state[0] !== spans.language[1] || spans.state[1] !== spans.state[0] + 1 || attention.prefixValidMask.slice(0, 128).some((valid) => !valid) || !attention.prefixValidMask[spans.state[0]] || attention.prefixValidMask.slice(spans.state[1]).some(Boolean)) throw new Error("Replay attention token spans or masks are invalid");
      if (!result.mass || ["front", "wrist", "language", "state", "padding"].some((key) => typeof result.mass[key as keyof typeof result.mass] !== "number" || !Number.isFinite(result.mass[key as keyof typeof result.mass]) || result.mass[key as keyof typeof result.mass] < 0 || result.mass[key as keyof typeof result.mass] > 1)) throw new Error("Replay attention mass is invalid");
      if (!close(Object.values(result.mass).reduce((a, b) => a + b, 0), 1)) throw new Error("Replay attention mass does not sum to one");
      for (const key of ["front", "wrist"] as const) {
        const signal = result.signals?.[key];
        if (!signal || signal.width !== 8 || signal.height !== 6 || signal.origin !== "top-left" || !Number.isFinite(signal.paddingMass) || signal.paddingMass < 0 || signal.paddingMass > 1) throw new Error("Replay attention grid is invalid");
        assertFiniteArray(signal.values, 48, `${key} attention grid`);
        if (signal.values.some((v) => v < 0 || v > 1) || !close(signal.values.reduce((a, b) => a + b, 0), result.mass[key])) throw new Error("Replay attention grid mass is invalid");
      }
      if (!close(result.signals.front.paddingMass + result.signals.wrist.paddingMass, result.mass.padding)) throw new Error("Replay padding mass is invalid");
      if (!Array.isArray(result.actions) || result.actions.length !== 16) throw new Error("Replay actions must contain 16 targets");
      for (const action of result.actions) assertFiniteArray(action, 6, "action");
      if (!Array.isArray(result.targetPoses) || JSON.stringify(result.targetPoses.map((pose) => pose?.actionIndex)) !== JSON.stringify([0, 7, 15])) throw new Error("Replay target pose indices are invalid");
      for (const pose of result.targetPoses) {
        if (!Array.isArray(pose.robotGeomTransforms) || pose.robotGeomTransforms.length === 0) throw new Error("Replay target pose geometry is missing");
        const seen = new Set<number>();
        for (const geom of pose.robotGeomTransforms) {
          if (!Number.isInteger(geom.id) || !geomIds.has(geom.id) || seen.has(geom.id)) throw new Error("Replay target pose has unknown geometry");
          seen.add(geom.id);
          assertFiniteArray(geom.position, 3, "target geometry position");
          assertFiniteArray(geom.quaternion, 4, "target geometry quaternion");
        }
      }
    }
  }
  if (inspection.stages) {
    const stageIds = [inspection.stages.approach, inspection.stages.grasp, inspection.stages.lift, inspection.stages.release];
    if (new Set(stageIds).size !== 4 || stageIds.some((id) => typeof id !== "string" || !episode.observations.some((obs) => obs.obsId === id && obs.modelResults))) throw new Error("Replay inspection stages are invalid");
  }
}

/** Decode and verify the exact bytes used for every diagnosed frame. */
export async function validateInspectionImages(episode: ReplayEpisode): Promise<void> {
  for (const obs of episode.observations) {
    if (!obs.modelResults || !obs.images) continue;
    for (const name of ["front", "wrist"] as const) {
      const url = obs.images[name];
      if (!url.startsWith("data:image/jpeg;base64,")) throw new Error("Replay inspection image must be JPEG");
      let bytes: Uint8Array<ArrayBuffer>;
      try { bytes = Uint8Array.from(atob(url.slice(url.indexOf(",") + 1)), (character) => character.charCodeAt(0)); }
      catch { throw new Error("Replay inspection image base64 is invalid"); }
      const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))).map((byte) => byte.toString(16).padStart(2, "0")).join("");
      if (Object.values(obs.modelResults).some((result) => result.inputImageDigests[name] !== hash)) throw new Error("Replay inspection image digest mismatch");
      const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }));
      const valid = bitmap.width === 640 && bitmap.height === 480;
      bitmap.close();
      if (!valid) throw new Error("Replay inspection image dimensions are invalid");
    }
  }
}

export function validateReplayEpisode(value: unknown): ReplayEpisode {
  if (!value || typeof value !== "object") throw new Error("Replay package must be a JSON object");
  const episode = value as Partial<ReplayEpisode>;
  if (episode.schemaVersion !== 1) throw new Error("Unsupported replay schemaVersion");
  if (typeof episode.episodeId !== "string" || !episode.episodeId) throw new Error("Replay episodeId is required");
  if (!episode.source || typeof episode.source.model !== "string" || typeof episode.source.engine !== "string" || !Number.isFinite(episode.source.physicsTimestepSeconds) || episode.source.physicsTimestepSeconds <= 0) {
    throw new Error("Replay source metadata is invalid");
  }
  if (typeof episode.coordinateConvention !== "string" || !episode.actionConvention || !Array.isArray(episode.actionConvention.order)) {
    throw new Error("Replay coordinate and action conventions are required");
  }
  if (!Array.isArray(episode.observations) || episode.observations.length === 0) throw new Error("Replay observations are required");
  let previousStep = -1;
  let previousTime = -1;
  const observationIds = new Set<string>();
  for (const observation of episode.observations) {
    if (!observation || !Number.isInteger(observation.physicsStep) || observation.physicsStep <= previousStep) {
      throw new Error("Replay physics_step values must be strictly increasing");
    }
    if (!Number.isFinite(observation.simTime) || observation.simTime < previousTime) throw new Error("Replay simTime values must not decrease");
    if (typeof observation.obsId !== "string" || observationIds.has(observation.obsId)) throw new Error("Replay obsId values must be unique strings");
    observationIds.add(observation.obsId);
    assertFiniteArray(observation.qpos, observation.qpos?.length ?? 0, "qpos");
    if (observation.qpos.length === 0 || !Number.isInteger(observation.sessionId) || !Number.isFinite(observation.simTime)) {
      throw new Error("Replay observation metadata is invalid");
    }
    for (const cameraName of ["front", "wrist"] as const) {
      const camera = observation.cameras?.[cameraName];
      if (!camera) throw new Error("Replay must contain front and wrist cameras");
      assertFiniteArray(camera.position, 3, `${cameraName} camera position`);
      assertFiniteArray(camera.rotation, 9, `${cameraName} camera rotation`);
      if (camera.width !== 640 || camera.height !== 480 || !Number.isFinite(camera.fovy)) throw new Error(`Replay ${cameraName} camera parameters are invalid`);
    }
    if (!Array.isArray(observation.geomPoses)) throw new Error("Replay geometry poses are required");
    for (const pose of observation.geomPoses) {
      assertFiniteArray(pose.position, 3, "geometry position");
      assertFiniteArray(pose.quaternion, 4, "geometry quaternion");
      assertFiniteArray(pose.size, 3, "geometry size");
      assertFiniteArray(pose.rgba, 4, "geometry color");
      if (!Number.isInteger(pose.id) || !Number.isInteger(pose.type) || !Number.isInteger(pose.meshId) || typeof pose.bodyName !== "string") {
        throw new Error("Replay geometry identifiers are invalid");
      }
    }
    if (observation.images && [observation.images.front, observation.images.wrist].some((image) => typeof image !== "string" || image.length > 12_000_000 || !/^data:image\/(jpeg|png|webp);base64,/.test(image))) {
      throw new Error("Replay camera images must be bounded inline image data URLs");
    }
    previousStep = observation.physicsStep;
    previousTime = observation.simTime;
  }
  validateInspection(episode as ReplayEpisode);
  return episode as ReplayEpisode;
}
