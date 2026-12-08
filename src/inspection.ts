import type { InspectionResult, ReplayInspection, ReplayObservation } from "./replay";

export const COMPARE_ALL_MODELS = "__compare__";

export type ModelStyle = {
  color: string;
  shortLabel: string;
};

const MODEL_STYLE_MAP: Record<string, ModelStyle> = {
  base: { color: "#a78bfa", shortLabel: "BASE" },
  retarget: { color: "#a78bfa", shortLabel: "RETARGET" },
  real020000: { color: "#f6ad55", shortLabel: "REAL-FT" },
  sim001000: { color: "#4fd1c5", shortLabel: "SIM-FT" },
};

const FALLBACK_COLORS = ["#a78bfa", "#f6ad55", "#4fd1c5", "#fc8181", "#93c5fd"] as const;

export type ModelForkEntry = {
  modelId: string;
  shortLabel: string;
  color: string;
  mass: InspectionResult["mass"];
  peakSignal: number;
  wristReachMm: number | null;
  gtErrorMm: number | null;
  action0: number[];
};

export type StageAnchor = {
  key: "approach" | "grasp" | "lift" | "release";
  indexLabel: string;
  label: string;
  obsId: string;
  obsIndex: number;
  simTime: number;
};

/** Resolve a consistent Swiss Editorial color and label for an inspection model. */
export function getModelStyle(modelId: string, index: number): ModelStyle {
  const known = MODEL_STYLE_MAP[modelId];
  if (known) return known;
  return {
    color: FALLBACK_COLORS[index % FALLBACK_COLORS.length],
    shortLabel: modelId.toUpperCase(),
  };
}

/** Compute the Fixed_Jaw centroid in MuJoCo world meters for a target pose or observation. */
export function fixedJawCentroid(
  transforms: readonly { id: number; position: readonly number[] }[],
  wristGeomIds: ReadonlySet<number>,
): [number, number, number] | null {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let count = 0;
  for (const pose of transforms) {
    if (!wristGeomIds.has(pose.id)) continue;
    sx += pose.position[0];
    sy += pose.position[1];
    sz += pose.position[2];
    count += 1;
  }
  return count > 0 ? [sx / count, sy / count, sz / count] : null;
}

/** Build ordered per-model comparison entries for a diagnosed observation. */
export function buildModelForkSummary(
  inspection: ReplayInspection,
  observation: ReplayObservation,
  groundTruthFuture?: ReplayObservation,
): ModelForkEntry[] {
  const results = observation.modelResults;
  if (!results) return [];
  const wristGeomIds = new Set(
    observation.geomPoses.filter((pose) => pose.bodyName === "Fixed_Jaw").map((pose) => pose.id),
  );
  const currentCentroid = fixedJawCentroid(observation.geomPoses, wristGeomIds);
  const gtCentroid = groundTruthFuture
    ? fixedJawCentroid(groundTruthFuture.geomPoses, wristGeomIds)
    : null;
  const entries: ModelForkEntry[] = [];
  inspection.models.forEach((model, index) => {
    const result = results[model.modelId];
    if (!result) return;
    const style = getModelStyle(model.modelId, index);
    const horizonPose = result.targetPoses[result.targetPoses.length - 1];
    const targetCentroid = horizonPose
      ? fixedJawCentroid(horizonPose.robotGeomTransforms, wristGeomIds)
      : null;
    const wristReachMm = currentCentroid && targetCentroid
      ? Math.hypot(
          targetCentroid[0] - currentCentroid[0],
          targetCentroid[1] - currentCentroid[1],
          targetCentroid[2] - currentCentroid[2],
        ) * 1000
      : null;
    const gtErrorMm = gtCentroid && targetCentroid
      ? Math.hypot(
          targetCentroid[0] - gtCentroid[0],
          targetCentroid[1] - gtCentroid[1],
          targetCentroid[2] - gtCentroid[2],
        ) * 1000
      : null;
    const peakSignal = Math.max(
      ...result.signals.front.values,
      ...result.signals.wrist.values,
    );
    entries.push({
      modelId: model.modelId,
      shortLabel: style.shortLabel,
      color: style.color,
      mass: result.mass,
      peakSignal,
      wristReachMm,
      gtErrorMm,
      action0: result.actions[0] ?? [],
    });
  });
  return entries;
}

export type ForkBracket = {
  prev: ReplayObservation;
  next: ReplayObservation;
  t: number;
};

/** Resolve the bracketing sampled observations around `simTime` (or `selectedIndex`) for continuous 3-model ghosts. */
export function resolveForkBracket(
  observations: readonly ReplayObservation[],
  selectedIndex: number,
  currentSimTime?: number,
): ForkBracket | null {
  if (observations.length === 0) return null;
  const clamped = Math.max(0, Math.min(selectedIndex, observations.length - 1));
  let prevIndex = -1;
  for (let index = clamped; index >= 0; index -= 1) {
    if (observations[index]?.modelResults) {
      prevIndex = index;
      break;
    }
  }
  let nextIndex = -1;
  for (let index = clamped + (prevIndex === clamped ? 1 : 0); index < observations.length; index += 1) {
    if (observations[index]?.modelResults) {
      nextIndex = index;
      break;
    }
  }
  if (prevIndex < 0 && nextIndex < 0) return null;
  if (prevIndex < 0) {
    const first = observations[nextIndex];
    return { prev: first, next: first, t: 0 };
  }
  if (nextIndex < 0 || prevIndex === nextIndex) {
    const last = observations[prevIndex];
    return { prev: last, next: last, t: 0 };
  }
  const prev = observations[prevIndex];
  const next = observations[nextIndex];
  const simTime = currentSimTime ?? observations[clamped].simTime;
  const span = next.simTime - prev.simTime;
  const t = span > 0 ? Math.max(0, Math.min(1, (simTime - prev.simTime) / span)) : 0;
  return { prev, next, t };
}

export type ForkReference = {
  obs: ReplayObservation;
  index: number;
  exact: boolean;
};

/** Resolve the exact sampled observation at `selectedIndex`, or the nearest reference stage for smooth HUD display. */
export function resolveForkReferenceObservation(
  observations: readonly ReplayObservation[],
  selectedIndex: number,
): ForkReference | null {
  if (observations.length === 0) return null;
  const clamped = Math.max(0, Math.min(selectedIndex, observations.length - 1));
  const current = observations[clamped];
  if (current?.modelResults) return { obs: current, index: clamped, exact: true };
  for (let index = clamped - 1; index >= 0; index -= 1) {
    if (observations[index]?.modelResults) return { obs: observations[index], index, exact: false };
  }
  for (let index = clamped + 1; index < observations.length; index += 1) {
    if (observations[index]?.modelResults) return { obs: observations[index], index, exact: false };
  }
  return null;
}

/** Map declared inspection stages to ordered timeline anchor metadata. */
export function buildStageAnchors(
  inspection: ReplayInspection | undefined,
  observations: readonly ReplayObservation[],
): StageAnchor[] {
  if (!inspection?.stages) return [];
  const order: Array<{ key: StageAnchor["key"]; indexLabel: string; label: string }> = [
    { key: "approach", indexLabel: "01", label: "APPROACH" },
    { key: "grasp", indexLabel: "02", label: "GRASP" },
    { key: "lift", indexLabel: "03", label: "LIFT" },
    { key: "release", indexLabel: "04", label: "RELEASE" },
  ];
  const anchors: StageAnchor[] = [];
  for (const item of order) {
    const obsId = inspection.stages[item.key];
    const obsIndex = observations.findIndex((obs) => obs.obsId === obsId);
    if (obsIndex < 0) continue;
    anchors.push({
      key: item.key,
      indexLabel: item.indexLabel,
      label: item.label,
      obsId,
      obsIndex,
      simTime: observations[obsIndex].simTime,
    });
  }
  return anchors;
}
