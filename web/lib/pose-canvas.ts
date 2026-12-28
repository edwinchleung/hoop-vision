export const COCO17_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
] as const;

export const DEFAULT_MIN_SCORE = 0.3;

export type Keypoints2D = number[][][];

/** Scale joints so the sequence fits inside a square canvas with margin. */
export function fitKeypointsToCanvas(
  keypoints: Keypoints2D,
  canvasSize: number,
  margin = 8,
): Keypoints2D {
  if (keypoints.length === 0) {
    return keypoints;
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const frame of keypoints) {
    for (const joint of frame) {
      const x = joint[0];
      const y = joint[1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        continue;
      }
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }
  if (!Number.isFinite(minX)) {
    return keypoints;
  }
  if (
    minX >= 0 &&
    minY >= 0 &&
    maxX < canvasSize &&
    maxY < canvasSize
  ) {
    return keypoints;
  }
  const span = Math.max(maxX - minX, maxY - minY, 1);
  const scale = (canvasSize - 2 * margin) / span;
  return keypoints.map((frame) =>
    frame.map(([x, y]) => [
      (x - minX) * scale + margin,
      (y - minY) * scale + margin,
    ]),
  );
}

export function allJointsInsideCanvas(
  keypoints: Keypoints2D,
  canvasSize: number,
): boolean {
  for (const frame of keypoints) {
    for (const joint of frame) {
      const x = joint[0];
      const y = joint[1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        continue;
      }
      if (x < 0 || y < 0 || x > canvasSize || y > canvasSize) {
        return false;
      }
    }
  }
  return true;
}

/** Draw one COCO-17 skeleton frame on a 2d canvas context. */
export function drawPoseFrame(
  ctx: CanvasRenderingContext2D,
  joints: number[][],
  scores: number[],
  size: number,
  minScore = DEFAULT_MIN_SCORE,
): void {
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = "#C2410C";
  ctx.lineWidth = 2;
  for (const [start, end] of COCO17_EDGES) {
    if ((scores[start] ?? 0) < minScore || (scores[end] ?? 0) < minScore) {
      continue;
    }
    const a = joints[start];
    const b = joints[end];
    if (!a || !b) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }

  ctx.fillStyle = "#C2410C";
  for (let index = 0; index < joints.length; index += 1) {
    if ((scores[index] ?? 0) < minScore) {
      continue;
    }
    const [x, y] = joints[index];
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}
