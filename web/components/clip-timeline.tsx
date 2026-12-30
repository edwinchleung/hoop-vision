"use client";

import { useRef } from "react";

import { clampRange, type FrameRange } from "@/lib/clip-ranges";
import { cn } from "@/lib/cn";
import type { SceneSpan } from "@/lib/library-scenes";

type TimelineRange = FrameRange & { id: number };

type ClipTimelineProps = {
  frameCount: number;
  scenes?: readonly SceneSpan[];
  selectedSceneIndex?: number | null;
  ranges: readonly TimelineRange[];
  selectedRangeId: number | null;
  disabled?: boolean;
  onSelectScene?: (index: number) => void;
  onSelectRange: (id: number) => void;
  onRangeChange: (id: number, next: FrameRange) => void;
};

function frameFromClientX(
  clientX: number,
  track: DOMRect,
  frameCount: number,
): number {
  if (track.width <= 0 || frameCount <= 1) {
    return 0;
  }
  const ratio = (clientX - track.left) / track.width;
  return Math.round(Math.min(1, Math.max(0, ratio)) * (frameCount - 1));
}

/** Range bars with touch-sized in/out handles for the selected clip. */
export function ClipTimeline({
  frameCount,
  scenes = [],
  selectedSceneIndex = null,
  ranges,
  selectedRangeId,
  disabled = false,
  onSelectScene,
  onSelectRange,
  onRangeChange,
}: ClipTimelineProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const last = Math.max(1, frameCount - 1);

  const startDrag = (
    event: React.PointerEvent<HTMLButtonElement>,
    range: TimelineRange,
    edge: "start" | "end",
  ) => {
    if (disabled) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const handle = event.currentTarget;
    handle.setPointerCapture(event.pointerId);

    const move = (moveEvent: PointerEvent) => {
      const track = trackRef.current?.getBoundingClientRect();
      if (!track) {
        return;
      }
      const frame = frameFromClientX(moveEvent.clientX, track, frameCount);
      const next =
        edge === "start"
          ? clampRange(Math.min(frame, range.endFrame), range.endFrame, frameCount)
          : clampRange(range.startFrame, Math.max(frame, range.startFrame), frameCount);
      onRangeChange(range.id, next);
    };
    const stop = (upEvent: PointerEvent) => {
      handle.releasePointerCapture(upEvent.pointerId);
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", stop);
      handle.removeEventListener("pointercancel", stop);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop);
    handle.addEventListener("pointercancel", stop);
  };

  return (
    <div className="space-y-2">
      <p className="text-sm font-medium text-ink">Timeline</p>
      <div
        ref={trackRef}
        className="relative h-12 touch-none rounded-lg border border-line bg-canvas"
        aria-label="Clip timeline"
      >
        {scenes.map((scene, index) => {
          const left = (scene.startFrame / last) * 100;
          const width =
            ((scene.endFrame - scene.startFrame) / last) * 100;
          const selected = index === selectedSceneIndex;
          return (
            <div
              key={`scene-${scene.startFrame}-${scene.endFrame}`}
              className={cn(
                "absolute top-0 bottom-0 rounded-md border",
                selected
                  ? "border-ink/40 bg-ink/10"
                  : "border-transparent bg-ink/5",
              )}
              style={{ left: `${left}%`, width: `${Math.max(width, 0.5)}%` }}
            >
              {onSelectScene ? (
                <button
                  type="button"
                  disabled={disabled}
                  aria-pressed={selected}
                  aria-label={`Scene ${index + 1}, frames ${scene.startFrame} to ${scene.endFrame}`}
                  onClick={() => {
                    onSelectScene(index);
                  }}
                  className="absolute inset-0 rounded-md outline-none focus-visible:ring-2 focus-visible:ring-accent"
                />
              ) : null}
            </div>
          );
        })}
        {ranges.map((range) => {
          const left = (range.startFrame / last) * 100;
          const width = ((range.endFrame - range.startFrame) / last) * 100;
          const selected = range.id === selectedRangeId;
          return (
            <div
              key={range.id}
              className={cn(
                "absolute top-1 bottom-1 rounded-md",
                selected ? "bg-accent/40" : "bg-accent/15",
              )}
              style={{ left: `${left}%`, width: `${Math.max(width, 1.5)}%` }}
            >
              <button
                type="button"
                disabled={disabled}
                aria-pressed={selected}
                aria-label={`Select frames ${range.startFrame} to ${range.endFrame}`}
                onClick={() => {
                  onSelectRange(range.id);
                }}
                className="absolute inset-0 rounded-md outline-none focus-visible:ring-2 focus-visible:ring-accent"
              />
              {selected ? (
                <>
                  <button
                    type="button"
                    disabled={disabled}
                    aria-label="Drag clip in point"
                    onPointerDown={(event) => {
                      startDrag(event, range, "start");
                    }}
                    className="absolute top-0 bottom-0 left-0 z-10 min-h-10 min-w-10 -translate-x-1/2 touch-none cursor-ew-resize rounded-md bg-accent outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  />
                  <button
                    type="button"
                    disabled={disabled}
                    aria-label="Drag clip out point"
                    onPointerDown={(event) => {
                      startDrag(event, range, "end");
                    }}
                    className="absolute top-0 right-0 bottom-0 z-10 min-h-10 min-w-10 translate-x-1/2 touch-none cursor-ew-resize rounded-md bg-accent outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  />
                </>
              ) : null}
            </div>
          );
        })}
      </div>
    </div>
  );
}
