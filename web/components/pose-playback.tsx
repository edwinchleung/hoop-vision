"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { cn } from "@/lib/cn";
import { canDrawMatchPose } from "@/lib/match-playback";
import {
  drawPoseFrame,
  fitKeypointsToCanvas,
  type Keypoints2D,
} from "@/lib/pose-canvas";

const CANVAS_SIZE = 280;

type PosePlaybackDualProps = {
  variant?: "dual";
  keypoints: Keypoints2D;
  scores: number[][];
  fps: number;
  phases?: Record<string, number>;
  matchPosePlaceholder: boolean;
  matchLabel: string;
  matchKeypoints: Keypoints2D | null;
  matchScores: number[][] | null;
};

type PosePlaybackSingleProps = {
  variant: "single";
  keypoints: Keypoints2D;
  scores: number[][];
  fps: number;
  phases?: Record<string, number>;
};

type PosePlaybackProps = PosePlaybackDualProps | PosePlaybackSingleProps;

export function PosePlayback(props: PosePlaybackProps) {
  const { keypoints, scores, fps } = props;
  const phases = props.phases;
  const single = props.variant === "single";
  const matchPosePlaceholder = single ? true : props.matchPosePlaceholder;
  const matchLabel = single ? "" : props.matchLabel;
  const matchKeypoints = single ? null : props.matchKeypoints;
  const matchScores = single ? null : props.matchScores;
  const frameCount = keypoints.length;
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const userCanvasRef = useRef<HTMLCanvasElement>(null);
  const matchCanvasRef = useRef<HTMLCanvasElement>(null);
  const sectionRef = useRef<HTMLElement>(null);

  const drawMatchPose =
    !single &&
    canDrawMatchPose(matchPosePlaceholder, matchKeypoints, matchScores);

  const fittedUser = useMemo(
    () => fitKeypointsToCanvas(keypoints, CANVAS_SIZE),
    [keypoints],
  );

  const fittedMatch = useMemo(() => {
    if (!drawMatchPose || !matchKeypoints) {
      return null;
    }
    return fitKeypointsToCanvas(matchKeypoints, CANVAS_SIZE);
  }, [drawMatchPose, matchKeypoints]);

  const paintFrame = useCallback(
    (index: number) => {
      const userCanvas = userCanvasRef.current;
      if (userCanvas) {
        const ctx = userCanvas.getContext("2d");
        if (ctx) {
          drawPoseFrame(ctx, fittedUser[index] ?? [], scores[index] ?? [], CANVAS_SIZE);
        }
      }
      if (drawMatchPose && fittedMatch && matchScores) {
        const matchCanvas = matchCanvasRef.current;
        if (matchCanvas) {
          const ctx = matchCanvas.getContext("2d");
          if (ctx) {
            drawPoseFrame(
              ctx,
              fittedMatch[index] ?? [],
              matchScores[index] ?? [],
              CANVAS_SIZE,
            );
          }
        }
      }
    },
    [drawMatchPose, fittedMatch, fittedUser, matchScores, scores],
  );

  useEffect(() => {
    paintFrame(frameIndex);
  }, [frameIndex, paintFrame]);

  useEffect(() => {
    if (!playing || frameCount <= 1) {
      return;
    }
    const intervalMs = Math.max(1000 / fps, 16);
    const timer = window.setInterval(() => {
      setFrameIndex((current) => (current + 1) % frameCount);
    }, intervalMs);
    return () => {
      window.clearInterval(timer);
    };
  }, [playing, frameCount, fps]);

  useEffect(() => {
    const node = sectionRef.current;
    if (!node) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (event.code === "Space") {
        event.preventDefault();
        setPlaying((value) => !value);
      }
      if (event.code === "ArrowLeft") {
        event.preventDefault();
        setFrameIndex((current) => Math.max(0, current - 1));
      }
      if (event.code === "ArrowRight") {
        event.preventDefault();
        setFrameIndex((current) => Math.min(frameCount - 1, current + 1));
      }
    };
    node.addEventListener("keydown", onKeyDown);
    return () => {
      node.removeEventListener("keydown", onKeyDown);
    };
  }, [frameCount]);

  if (frameCount === 0) {
    return null;
  }

  return (
    <section
      ref={sectionRef}
      tabIndex={0}
      aria-label={single ? "Pose playback" : "Dual pose playback"}
      className="rounded-xl border border-court-line/25 bg-court-wood/40 p-4 outline-none focus-visible:ring-2 focus-visible:ring-court-accent"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-sm font-semibold text-court-cream">
          {single ? "Playback" : "Dual playback"}
        </h3>
        <p className="text-xs text-court-muted">
          Space play/pause · ←/→ scrub
        </p>
      </div>

      <div
        className={cn(
          "mt-4 grid gap-4",
          single ? "grid-cols-1 justify-items-center" : "sm:grid-cols-2",
        )}
      >
        <PlaybackPane label={single ? "Shot" : "You"} canvasRef={userCanvasRef} />
        {!single ? (
          drawMatchPose ? (
            <PlaybackPane label={matchLabel} canvasRef={matchCanvasRef} />
          ) : (
            <div
              className="flex aspect-square flex-col items-center justify-center rounded-lg border border-dashed border-court-line/35 bg-court-floor/80 p-4 text-center"
              aria-label="Match pose unavailable"
            >
              <p className="text-sm font-medium text-court-cream">
                Match pose unavailable
              </p>
              <p className="mt-1 text-xs text-court-muted">
                No cataloged library pose for this match.
              </p>
            </div>
          )
        ) : null}
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => {
            setPlaying((value) => !value);
          }}
          className={cn(
            "rounded-lg bg-court-accent px-4 py-2 text-sm font-semibold text-court-floor",
            "outline-none focus-visible:ring-2 focus-visible:ring-court-cream focus-visible:ring-offset-2 focus-visible:ring-offset-court-wood",
          )}
          aria-pressed={playing}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <PhaseScrubber
          frameIndex={frameIndex}
          frameCount={frameCount}
          phases={phases}
          onFrameIndexChange={setFrameIndex}
        />
      </div>
    </section>
  );
}

const PHASE_TICK_LABELS: ReadonlyArray<{ key: string; title: string }> = [
  { key: "dip", title: "Dip" },
  { key: "set", title: "Set" },
  { key: "release", title: "Release" },
];

function PhaseScrubber({
  frameIndex,
  frameCount,
  phases,
  onFrameIndexChange,
}: {
  frameIndex: number;
  frameCount: number;
  phases?: Record<string, number>;
  onFrameIndexChange: (index: number) => void;
}) {
  const maxIndex = Math.max(0, frameCount - 1);
  const ticks = PHASE_TICK_LABELS.flatMap(({ key, title }) => {
    const value = phases?.[key];
    if (value === undefined || !Number.isFinite(value)) {
      return [];
    }
    const index = Math.min(maxIndex, Math.max(0, Math.round(value)));
    const positionPct = maxIndex > 0 ? (index / maxIndex) * 100 : 0;
    return [{ key, title, index, positionPct }];
  });

  return (
    <label className="flex min-w-[12rem] flex-1 items-center gap-2 text-xs text-court-muted">
      <span className="sr-only">Scrub playback frame</span>
      <div className="relative w-full">
        {ticks.length > 0 ? (
          <div
            className="pointer-events-none absolute inset-x-0 top-1/2 z-0 h-0 -translate-y-1/2"
            aria-hidden
          >
            {ticks.map((tick) => (
              <span
                key={tick.key}
                title={tick.title}
                className="absolute bottom-0 h-2 w-0.5 -translate-x-1/2 rounded-full bg-court-accent/80"
                style={{ left: `${tick.positionPct}%` }}
              />
            ))}
          </div>
        ) : null}
        <input
          type="range"
          min={0}
          max={maxIndex}
          value={frameIndex}
          onChange={(event) => {
            onFrameIndexChange(Number(event.target.value));
          }}
          className="relative z-[1] w-full accent-court-accent"
        />
      </div>
      <span className="font-mono tabular-nums">
        {frameIndex + 1}/{frameCount}
      </span>
    </label>
  );
}

function PlaybackPane({
  label,
  canvasRef,
}: {
  label: string;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}) {
  return (
    <figure className="flex flex-col items-center gap-2">
      <canvas
        ref={canvasRef}
        width={CANVAS_SIZE}
        height={CANVAS_SIZE}
        className="w-full max-w-[280px] rounded-lg border border-court-line/20 bg-court-floor"
        aria-label={`${label} pose frame`}
      />
      <figcaption className="text-xs font-medium uppercase tracking-wide text-court-muted">
        {label}
      </figcaption>
    </figure>
  );
}