"use client";

import Image from "next/image";
import { useCallback, useEffect, useRef, useState } from "react";

import { StatusBanner } from "@/components/ui/status-banner";
import { cn } from "@/lib/cn";
import {
  mapDisplayClickToNatural,
  mapNaturalToDisplayPercent,
  type NaturalPoint,
} from "@/lib/click-map";

type LockPreviewProps = {
  previewUrl: string;
  naturalWidth: number;
  naturalHeight: number;
  click: NaturalPoint | null;
  onClickPoint: (point: NaturalPoint) => void;
  frameIndex: number;
  frameCount: number;
  onFrameIndexChange: (frameIndex: number) => void;
  needsClickHint?: boolean;
};

export function LockPreview({
  previewUrl,
  naturalWidth,
  naturalHeight,
  click,
  onClickPoint,
  frameIndex,
  frameCount,
  onFrameIndexChange,
  needsClickHint = false,
}: LockPreviewProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [displaySize, setDisplaySize] = useState({ width: 0, height: 0 });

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

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    const element = containerRef.current;
    if (!element) {
      return;
    }
    const rect = element.getBoundingClientRect();
    const mapped = mapDisplayClickToNatural(event.clientX, event.clientY, {
      rect,
      naturalWidth,
      naturalHeight,
    });
    if (mapped) {
      onClickPoint(mapped);
    }
  };

  const marker =
    click && displaySize.width > 0
      ? mapNaturalToDisplayPercent(click.x, click.y, {
          naturalWidth,
          naturalHeight,
          displayWidth: displaySize.width,
          displayHeight: displaySize.height,
        })
      : null;

  const maxFrame = Math.max(0, frameCount - 1);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-ink">Shooter lock</p>
        {needsClickHint ? (
          <StatusBanner tone="warning" className="py-2">
            Click the shooter on the preview, then retry.
          </StatusBanner>
        ) : (
          <p className="text-xs text-muted">
            Click the shooter to set the lock point.
          </p>
        )}
      </div>
      {frameCount > 1 ? (
        <div className="flex flex-wrap items-center gap-3">
          <label className="text-xs font-medium text-muted" htmlFor="lock-frame">
            Preview frame
          </label>
          <input
            id="lock-frame"
            type="range"
            min={0}
            max={maxFrame}
            step={1}
            value={Math.min(frameIndex, maxFrame)}
            onChange={(event) => {
              onFrameIndexChange(Number(event.target.value));
            }}
            className="min-w-[8rem] flex-1 accent-accent"
            aria-valuemin={0}
            aria-valuemax={maxFrame}
            aria-valuenow={frameIndex}
          />
          <span className="text-xs tabular-nums text-muted">
            {frameIndex + 1} / {frameCount}
          </span>
        </div>
      ) : null}
      <div
        ref={containerRef}
        className="relative aspect-video w-full overflow-hidden rounded-xl border border-line bg-canvas"
      >
        <Image
          src={previewUrl}
          alt="Lock preview frame"
          fill
          unoptimized
          className="object-contain"
          onLoad={updateDisplaySize}
          sizes="(max-width: 768px) 100vw, 960px"
        />
        <button
          type="button"
          onClick={handleClick}
          className={cn(
            "absolute inset-0 cursor-crosshair bg-transparent",
            "outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent",
          )}
          aria-label="Click the shooter on the lock preview frame"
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
    </div>
  );
}
