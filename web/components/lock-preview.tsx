"use client";

import Image from "next/image";
import { useCallback, useEffect, useRef, useState } from "react";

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
  needsClickHint?: boolean;
};

export function LockPreview({
  previewUrl,
  naturalWidth,
  naturalHeight,
  click,
  onClickPoint,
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

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-court-cream">Shooter lock</p>
        {needsClickHint ? (
          <p className="text-sm text-amber-200" role="status">
            Click the shooter on the preview, then retry.
          </p>
        ) : (
          <p className="text-xs text-court-muted">
            Click the shooter to set the lock point.
          </p>
        )}
      </div>
      <div
        ref={containerRef}
        className="relative aspect-video w-full overflow-hidden rounded-xl border border-court-line/30 bg-court-floor"
      >
        <Image
          src={previewUrl}
          alt="First frame preview"
          fill
          unoptimized
          className="object-contain"
          onLoad={updateDisplaySize}
          sizes="(max-width: 768px) 100vw, 640px"
        />
        <button
          type="button"
          onClick={handleClick}
          className={cn(
            "absolute inset-0 cursor-crosshair bg-transparent",
            "outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-court-accent",
          )}
          aria-label="Click the shooter on the first frame preview"
        />
        {marker ? (
          <span
            className="pointer-events-none absolute size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-court-accent bg-court-accent/30 shadow"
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