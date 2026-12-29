"use client";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cn";
import type { EditableClipRange } from "@/lib/clip-ranges";

type ClipRangeListProps = {
  ranges: readonly EditableClipRange[];
  selectedRangeId: number | null;
  disabled?: boolean;
  onSelectRange: (id: number) => void;
  onAddClip: () => void;
  onDeleteSelected: () => void;
};

/** Proposed or hand-marked shot ranges for the active highlight. */
export function ClipRangeList({
  ranges,
  selectedRangeId,
  disabled = false,
  onSelectRange,
  onAddClip,
  onDeleteSelected,
}: ClipRangeListProps) {
  return (
    <div className="space-y-3">
      <div className="flex flex-col gap-2 sm:flex-row">
        <Button
          variant="secondary"
          disabled={disabled}
          className="w-full sm:w-auto"
          onClick={onAddClip}
        >
          Add clip
        </Button>
        <Button
          variant="ghost"
          disabled={disabled || selectedRangeId === null}
          className="w-full sm:w-auto"
          onClick={onDeleteSelected}
        >
          Delete clip
        </Button>
      </div>
      {ranges.length === 0 ? (
        <p className="text-sm text-muted">No clip ranges yet.</p>
      ) : (
        <ul className="divide-y divide-line rounded-lg border border-line">
          {ranges.map((range, index) => {
            const selected = range.id === selectedRangeId;
            return (
              <li key={range.id}>
                <button
                  type="button"
                  disabled={disabled}
                  aria-pressed={selected}
                  onClick={() => {
                    onSelectRange(range.id);
                  }}
                  className={cn(
                    "flex min-h-10 w-full flex-col items-start gap-1 px-3 py-2 text-left text-sm outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent",
                    selected ? "bg-accent/10 text-ink" : "bg-surface text-ink hover:bg-canvas",
                  )}
                >
                  <span className="font-medium">
                    Clip {index + 1}: frames {range.startFrame}–{range.endFrame}
                  </span>
                  <span className="text-xs text-muted">
                    {range.click
                      ? `Lock at frame ${range.click.frame}`
                      : "Click the shooter on this clip"}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
