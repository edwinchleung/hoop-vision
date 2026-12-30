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
export const POSE_FIT_PADDING = 8;

const POSE_STROKE_REF_SIZE = 280;
const POSE_JOINT_RADIUS = 3;

export type Keypoints2D = number[][][];

/** Stroke and joint scale relative to a 280px reference canvas. */
export function poseStrokeScale(canvasSize: number): number {
  return Math.max(1, canvasSize / POSE_STROKE_REF_SIZE);
}

/** Joint marker radius for a square canvas of the given size. */
export function poseJointRadius(canvasSize: number): number {
  return POSE_JOINT_RADIUS * poseStrokeScale(canvasSize);
}

/** Fit margin that keeps scaled joint markers inside the canvas. */
export function poseFitMargin(
  canvasSize: number,
  padding = POSE_FIT_PADDING,
): number {
  return Math.ceil(poseJointRadius(canvasSize)) + padding;
}

/** Scale joints so the sequence fits inside a square canvas with margin. */
export function fitKeypointsToCanvas(
  keypoints: Keypoints2D,
  canvasSize: number,
  margin = POSE_FIT_PADDING,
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
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const span = Math.max(spanX, spanY, 1);
  const inner = canvasSize - 2 * margin;
  const scale = inner / span;
  const offsetX = margin + (inner - spanX * scale) / 2;
  const offsetY = margin + (inner - spanY * scale) / 2;
  return keypoints.map((frame) =>
    frame.map(([x, y]) => [
      (x - minX) * scale + offsetX,
      (y - minY) * scale + offsetY,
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
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, size, size);

  const strokeScale = poseStrokeScale(size);
  ctx.strokeStyle = "#BDBDBD";
  ctx.lineWidth = 2 * strokeScale;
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

  ctx.fillStyle = "#FFFFFF";
  const jointRadius = poseJointRadius(size);
  for (let index = 0; index < joints.length; index += 1) {
    if ((scores[index] ?? 0) < minScore) {
      continue;
    }
    const [x, y] = joints[index];
    ctx.beginPath();
    ctx.arc(x, y, jointRadius, 0, Math.PI * 2);
    ctx.fill();
  }
}
