import type { EditableClipRange } from "@/lib/clip-ranges";
import { frameInRange } from "@/lib/clip-ranges";

export type SceneSpan = {
  startFrame: number;
  endFrame: number;
};

type ProposedRange = {
  start_frame: number;
  end_frame: number;
};

/** True when a clip’s start frame lies inside the scene (inclusive). */
export function clipBelongsToScene(
  clipStartFrame: number,
  scene: SceneSpan,
): boolean {
  return frameInRange(clipStartFrame, scene);
}

/**
 * Keep clips outside the open scene; replace clips that belong to it with proposals.
 * New clips get unique ids after the current max id.
 */
export function mergeSceneProposeRanges(
  existing: readonly EditableClipRange[],
  proposed: readonly ProposedRange[],
  scene: SceneSpan,
): EditableClipRange[] {
  const kept = existing.filter(
    (range) => !clipBelongsToScene(range.startFrame, scene),
  );
  const nextId =
    existing.reduce((maxId, range) => Math.max(maxId, range.id), 0) + 1;
  const added = proposed.map((range, index) => ({
    id: nextId + index,
    startFrame: range.start_frame,
    endFrame: range.end_frame,
    click: null,
    jerseyNumber: "",
    teamColor: "",
  }));
  return [...kept, ...added].sort((a, b) => a.startFrame - b.startFrame);
}
