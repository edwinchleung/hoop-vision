"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import {
  mapDisplayClickToNatural,
  mapNaturalToDisplayPercent,
  type NaturalPoint,
} from "@/lib/click-map";
import { frameFromTime, timeFromFrame } from "@/lib/clip-ranges";
import { cn } from "@/lib/cn";

type ClipVideoStageProps = {
  src: string;
  fps: number;
  frameCount: number;
  frameIndex: number;
  click: NaturalPoint | null;
  disabled?: boolean;
  onFrameIndexChange: (frameIndex: number) => void;
  onClickPoint: (point: NaturalPoint, frameIndex: number) => void;
};

/** HTML5 highlight player with a click overlay mapped through videoWidth/Height. */
export function ClipVideoStage({
  src,
  fps,
  frameCount,
  frameIndex,
  click,
  disabled = false,
  onFrameIndexChange,
  onClickPoint,
}: ClipVideoStageProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [displaySize, setDisplaySize] = useState({ width: 0, height: 0 });
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });
  const [playing, setPlaying] = useState(false);

  const updateDisplaySize = useCallback(() => {
    const element = containerRef.current;
    if (!element) {
      return;
    }
    setDisplaySize({
      width: element.clientWidth,
      height: element.clientHeight,
    });
  }, []);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) {
      return;
    }
    updateDisplaySize();
    const observer = new ResizeObserver(() => {
      updateDisplaySize();
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
    };
  }, [updateDisplaySize]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || fps <= 0) {
      return;
    }
    const target = timeFromFrame(frameIndex, fps);
    if (Math.abs(video.currentTime - target) > 0.5 / fps) {
      video.currentTime = target;
    }
  }, [frameIndex, fps, src]);

  const syncNaturalSize = () => {
    const video = videoRef.current;
    if (!video) {
      return;
    }
    setNaturalSize({ width: video.videoWidth, height: video.videoHeight });
    updateDisplaySize();
  };

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) {
      return;
    }
    const next = frameFromTime(video.currentTime, fps, frameCount);
    if (next !== frameIndex) {
      onFrameIndexChange(next);
    }
  };

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    if (disabled) {
      return;
    }
    const element = containerRef.current;
    const video = videoRef.current;
    if (!element || !video || video.videoWidth <= 0 || video.videoHeight <= 0) {
      return;
    }
    const rect = element.getBoundingClientRect();
    const mapped = mapDisplayClickToNatural(event.clientX, event.clientY, {
      rect,
      naturalWidth: video.videoWidth,
      naturalHeight: video.videoHeight,
    });
    if (!mapped) {
      return;
    }
    const clickFrame = frameFromTime(video.currentTime, fps, frameCount);
    onClickPoint(mapped, clickFrame);
  };

  const marker =
    click && displaySize.width > 0 && naturalSize.width > 0
      ? mapNaturalToDisplayPercent(click.x, click.y, {
          naturalWidth: naturalSize.width,
          naturalHeight: naturalSize.height,
          displayWidth: displaySize.width,
          displayHeight: displaySize.height,
        })
      : null;

  const maxFrame = Math.max(0, frameCount - 1);

  return (
    <div className="space-y-3">
      <div
        ref={containerRef}
        className="relative aspect-video w-full overflow-hidden rounded-xl border border-line bg-canvas"
      >
        <video
          ref={videoRef}
          src={src}
          playsInline
          muted
          preload="auto"
          className="h-full w-full object-contain"
          onLoadedMetadata={syncNaturalSize}
          onTimeUpdate={handleTimeUpdate}
          onPlay={() => {
            setPlaying(true);
          }}
          onPause={() => {
            setPlaying(false);
          }}
        >
          Your browser does not support the video tag.
        </video>
        <button
          type="button"
          disabled={disabled}
          onClick={handleClick}
          className={cn(
            "absolute inset-0 cursor-crosshair bg-transparent",
            "outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent",
          )}
          aria-label="Click the shooter on the video"
        />
        {marker ? (
          <span
            className="pointer-events-none absolute size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-accent bg-accent/30 shadow"
            style={{
              left: `${marker.leftPercent}%`,
              top: `${marker.topPercent}%`,
            }}
            aria-hidden
          />
        ) : null}
      </div>
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <Button
          variant="secondary"
          disabled={disabled}
          className="w-full sm:w-auto"
          onClick={() => {
            const video = videoRef.current;
            if (!video) {
              return;
            }
            if (video.paused) {
              void video.play();
            } else {
              video.pause();
            }
          }}
        >
          {playing ? "Pause" : "Play"}
        </Button>
        <label className="sr-only" htmlFor="clip-frame">
          Video frame
        </label>
        <input
          id="clip-frame"
          type="range"
          min={0}
          max={maxFrame}
          step={1}
          disabled={disabled}
          value={Math.min(frameIndex, maxFrame)}
          onChange={(event) => {
            onFrameIndexChange(Number(event.target.value));
          }}
          className="min-h-10 min-w-[8rem] flex-1 accent-accent"
          aria-valuemin={0}
          aria-valuemax={maxFrame}
          aria-valuenow={frameIndex}
        />
        <span className="text-xs tabular-nums text-muted">
          {frameIndex + 1} / {frameCount}
        </span>
      </div>
    </div>
  );
}
