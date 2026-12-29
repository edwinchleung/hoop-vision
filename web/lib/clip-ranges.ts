export type FrameRange = {
  startFrame: number;
  endFrame: number;
};

export type ClipRangeClick = {
  x: number;
  y: number;
  frame: number;
};

export type EditableClipRange = FrameRange & {
  id: number;
  click: ClipRangeClick | null;
  jerseyNumber: string;
  teamColor: string;
};

/** Clamp a frame index into `[0, frameCount - 1]`. */
export function clampFrame(frame: number, frameCount: number): number {
  if (frameCount <= 0) {
    return 0;
  }
  return Math.min(Math.max(0, Math.round(frame)), frameCount - 1);
}

/** Convert playback time to a source frame index. */
export function frameFromTime(
  currentTime: number,
  fps: number,
  frameCount: number,
): number {
  if (!Number.isFinite(currentTime) || !Number.isFinite(fps) || fps <= 0) {
    return 0;
  }
  return clampFrame(Math.round(currentTime * fps), frameCount);
}

/** Convert a source frame index to HTML video `currentTime`. */
export function timeFromFrame(frame: number, fps: number): number {
  if (!Number.isFinite(fps) || fps <= 0) {
    return 0;
  }
  return Math.max(0, frame) / fps;
}

/** Enforce `0 <= start <= end < frameCount`. */
export function clampRange(
  startFrame: number,
  endFrame: number,
  frameCount: number,
): FrameRange {
  const last = Math.max(0, frameCount - 1);
  const start = Math.min(Math.max(0, Math.round(startFrame)), last);
  const end = Math.min(Math.max(0, Math.round(endFrame)), last);
  if (start <= end) {
    return { startFrame: start, endFrame: end };
  }
  return { startFrame: end, endFrame: start };
}

/**
 * Default range for Add clip: whole clip when shorter than 3 frames,
 * otherwise current frame through current + round(fps).
 */
export function defaultAddedRange(
  currentFrame: number,
  frameCount: number,
  fps: number,
): FrameRange {
  if (frameCount < 3) {
    return { startFrame: 0, endFrame: Math.max(0, frameCount - 1) };
  }
  const startFrame = clampFrame(currentFrame, frameCount);
  const windowFrames = Math.max(1, Math.round(fps));
  return {
    startFrame,
    endFrame: Math.min(frameCount - 1, startFrame + windowFrames),
  };
}

/** Append one clip range. */
export function addClipRange<T extends FrameRange>(
  ranges: readonly T[],
  next: T,
): T[] {
  return [...ranges, next];
}

/** Drop the range with `id`. */
export function deleteClipRange<T extends { id: number }>(
  ranges: readonly T[],
  id: number,
): T[] {
  return ranges.filter((range) => range.id !== id);
}

/** True when `frame` is inside the inclusive `[startFrame, endFrame]` window. */
export function frameInRange(frame: number, range: FrameRange): boolean {
  return frame >= range.startFrame && frame <= range.endFrame;
}

/** True when a kept click sits on a frame inside its range. */
export function clickInRange(
  click: ClipRangeClick,
  range: FrameRange,
): boolean {
  return frameInRange(click.frame, range);
}

/** Drop a shooter click that no longer falls inside the range. */
export function clearClickOutsideRange<
  T extends FrameRange & { click: ClipRangeClick | null },
>(range: T): T {
  if (range.click === null || clickInRange(range.click, range)) {
    return range;
  }
  return { ...range, click: null };
}

/** True when any kept range still needs a shooter click. */
export function rangesMissingClick(
  ranges: readonly { click: ClipRangeClick | null }[],
): boolean {
  return ranges.some((range) => range.click === null);
}

/** True when any kept click is outside its range. */
export function rangesClickOutside(
  ranges: readonly (FrameRange & { click: ClipRangeClick | null })[],
): boolean {
  return ranges.some(
    (range) => range.click !== null && !clickInRange(range.click, range),
  );
}
