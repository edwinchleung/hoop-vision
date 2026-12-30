"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import {
  drawPoseFrame,
  fitKeypointsToCanvas,
  poseFitMargin,
  type Keypoints2D,
} from "@/lib/pose-canvas";

const FALLBACK_CANVAS_SIZE = 280;

export type ShooterScenePose = {
  sceneStart: number;
  keypoints: Keypoints2D;
  scores: number[][];
};

/** Draw Find shots pose in a canvas synced to the Library player frame. */
export function ShooterSkeletonBox({
  pose,
  frameIndex,
}: {
  pose: ShooterScenePose;
  frameIndex: number;
}) {
  const [canvasSize, setCanvasSize] = useState(FALLBACK_CANVAS_SIZE);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const paneRef = useRef<HTMLDivElement>(null);
  const localIndex = frameIndex - pose.sceneStart;
  const poseFailed = pose.keypoints.length === 0;
  const outsideScene =
    !poseFailed && (localIndex < 0 || localIndex >= pose.keypoints.length);
  const fitMargin = poseFitMargin(canvasSize);
  const fitted = useMemo(
    () => fitKeypointsToCanvas(pose.keypoints, canvasSize, fitMargin),
    [pose.keypoints, canvasSize, fitMargin],
  );

  useEffect(() => {
    const pane = paneRef.current;
    if (!pane) {
      return;
    }
    const updateSize = () => {
      const next = Math.max(1, Math.round(pane.clientWidth));
      setCanvasSize((current) => (current === next ? current : next));
    };
    updateSize();
    const observer = new ResizeObserver(() => {
      updateSize();
    });
    observer.observe(pane);
    return () => {
      observer.disconnect();
    };
  }, [poseFailed, outsideScene]);

  useEffect(() => {
    if (poseFailed || outsideScene) {
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }
    drawPoseFrame(
      ctx,
      fitted[localIndex] ?? [],
      pose.scores[localIndex] ?? [],
      canvasSize,
    );
  }, [canvasSize, fitted, localIndex, outsideScene, pose.scores, poseFailed]);

  return (
    <figure className="flex w-full flex-col gap-2">
      <div
        ref={paneRef}
        className="flex aspect-square w-full items-center justify-center border border-line bg-canvas"
      >
        {poseFailed ? (
          <p className="px-4 text-center text-sm text-muted">
            Shooter pose is unavailable.
          </p>
        ) : outsideScene ? (
          <p className="px-4 text-center text-sm text-muted">
            Skeleton is for the opened scene.
          </p>
        ) : (
          <canvas
            ref={canvasRef}
            width={canvasSize}
            height={canvasSize}
            className="aspect-square w-full bg-canvas"
            aria-label="Shooter skeleton"
          />
        )}
      </div>
      <figcaption className="text-xs font-medium uppercase tracking-wide text-saffron">
        Shooter skeleton
      </figcaption>
    </figure>
  );
}
