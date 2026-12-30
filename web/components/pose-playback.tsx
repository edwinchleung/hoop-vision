"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cn";
import { canDrawMatchPose } from "@/lib/match-playback";
import {
  drawPoseFrame,
  fitKeypointsToCanvas,
  poseFitMargin,
  type Keypoints2D,
} from "@/lib/pose-canvas";

const FALLBACK_CANVAS_SIZE = 320;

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
  const [canvasSize, setCanvasSize] = useState(FALLBACK_CANVAS_SIZE);
  const userCanvasRef = useRef<HTMLCanvasElement>(null);
  const matchCanvasRef = useRef<HTMLCanvasElement>(null);
  const sectionRef = useRef<HTMLElement>(null);
  const paneRef = useRef<HTMLDivElement>(null);

  const drawMatchPose =
    !single &&
    canDrawMatchPose(matchPosePlaceholder, matchKeypoints, matchScores);

  const fitMargin = poseFitMargin(canvasSize);

  const fittedUser = useMemo(
    () => fitKeypointsToCanvas(keypoints, canvasSize, fitMargin),
    [keypoints, canvasSize, fitMargin],
  );

  const fittedMatch = useMemo(() => {
    if (!drawMatchPose || !matchKeypoints) {
      return null;
    }
    return fitKeypointsToCanvas(matchKeypoints, canvasSize, fitMargin);
  }, [drawMatchPose, matchKeypoints, canvasSize, fitMargin]);

  const paintFrame = useCallback(
    (index: number) => {
      const userCanvas = userCanvasRef.current;
      if (userCanvas) {
        const ctx = userCanvas.getContext("2d");
        if (ctx) {
          drawPoseFrame(ctx, fittedUser[index] ?? [], scores[index] ?? [], canvasSize);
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
              canvasSize,
            );
          }
        }
      }
    },
    [canvasSize, drawMatchPose, fittedMatch, fittedUser, matchScores, scores],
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
  }, [frameCount]);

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
      className="border-y border-line py-4 outline-none focus-visible:ring-2 focus-visible:ring-accent"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-sm font-semibold text-ink">
          {single ? "Playback" : "Dual playback"}
        </h3>
        <p className="text-xs text-muted">
          Space play/pause · ←/→ scrub
        </p>
      </div>

      <div
        className={cn(
          "mt-4 grid gap-4",
          single ? "grid-cols-1" : "grid-cols-1 sm:grid-cols-2",
        )}
      >
        <PlaybackPane
          label={single ? "Shot" : "You"}
          canvasRef={userCanvasRef}
          paneRef={paneRef}
          canvasSize={canvasSize}
        />
        {!single ? (
          drawMatchPose ? (
            <PlaybackPane
              label={matchLabel}
              canvasRef={matchCanvasRef}
              canvasSize={canvasSize}
            />
          ) : (
            <div
              className="flex aspect-square w-full flex-col items-center justify-center rounded-lg border border-dashed border-line bg-canvas p-4 text-center"
              aria-label="Match pose unavailable"
            >
              <p className="text-sm font-medium text-ink">
                Match pose unavailable
              </p>
              <p className="mt-1 text-xs text-muted">
                No cataloged library pose for this match.
              </p>
            </div>
          )
        ) : null}
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button
          variant="secondary"
          onClick={() => {
            setPlaying((value) => !value);
          }}
          aria-pressed={playing}
        >
          {playing ? "Pause" : "Play"}
        </Button>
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
    <label className="flex min-w-[12rem] flex-1 items-center gap-2 text-xs text-muted">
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
                className="absolute bottom-0 h-2 w-0.5 -translate-x-1/2 rounded-full bg-accent/80"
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
          className="relative z-[1] h-10 w-full accent-accent"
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
  paneRef,
  canvasSize,
}: {
  label: string;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  paneRef?: React.RefObject<HTMLDivElement | null>;
  canvasSize: number;
}) {
  return (
    <figure className="flex w-full flex-col gap-2">
      <div ref={paneRef} className="w-full">
        <canvas
          ref={canvasRef}
          width={canvasSize}
          height={canvasSize}
          className="aspect-square w-full border border-line bg-canvas"
          aria-label={`${label} pose frame`}
        />
      </div>
      <figcaption className="text-xs font-medium uppercase tracking-wide text-saffron">
        {label}
      </figcaption>
    </figure>
  );
}
