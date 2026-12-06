import type { WorkerSnapshot } from "./protocol";

export type ReplayImageSet = { front: string; wrist: string };

export type ReplayObservation = WorkerSnapshot & {
  obsId: string;
  images?: ReplayImageSet;
};

export type ReplayEpisode = {
  schemaVersion: 1;
  episodeId: string;
  source: { model: string; engine: string; physicsTimestepSeconds: number };
  coordinateConvention: string;
  actionConvention: { order: string[]; armUnits: string; gripperUnits: string };
  observations: ReplayObservation[];
};

function assertFiniteArray(value: unknown, length: number, label: string): asserts value is number[] {
  if (!Array.isArray(value) || value.length !== length || value.some((entry) => typeof entry !== "number" || !Number.isFinite(entry))) {
    throw new Error(`Replay ${label} must contain ${length} finite numbers`);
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
  return episode as ReplayEpisode;
}
