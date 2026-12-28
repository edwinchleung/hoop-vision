"use client";

import { Surface } from "@/components/ui/surface";
import { cn } from "@/lib/cn";
import type { JobStage, JobStatus } from "@/lib/contracts";

const STAGES: JobStage[] = ["upload", "lock", "pose", "match", "done"];

const STAGE_LABELS: Record<JobStage, string> = {
  upload: "Upload",
  lock: "Shooter lock",
  pose: "Pose extract",
  match: "Motion match",
  done: "Done",
};

export function JobProgress({
  status,
  stage,
  error,
}: {
  status: JobStatus;
  stage: JobStage;
  error: string | null;
}) {
  const activeIndex = Math.max(STAGES.indexOf(stage), 0);

  return (
    <Surface>
      <section aria-label="Processing progress">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-sm font-medium text-ink">
            {status === "queued" && "Queued…"}
            {status === "running" && `Running — ${STAGE_LABELS[stage]}`}
            {status === "succeeded" && "Complete"}
            {status === "failed" && "Failed"}
          </p>
          <p className="font-mono text-xs uppercase tracking-wide text-muted">
            Stage: {STAGE_LABELS[stage]}
          </p>
        </div>

        <ol className="mt-4 flex flex-wrap gap-2" aria-label="Pipeline stages">
          {STAGES.map((item, index) => {
            const reached =
              index <= activeIndex ||
              status === "succeeded" ||
              (status === "failed" && stage === "done");
            const current = item === stage && status === "running";
            return (
              <li
                key={item}
                className={cn(
                  "rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset",
                  reached
                    ? "bg-accent/10 text-ink ring-accent/40"
                    : "bg-canvas text-muted ring-line",
                  current && "ring-accent",
                )}
              >
                {STAGE_LABELS[item]}
              </li>
            );
          })}
        </ol>

        {error ? (
          <p className="mt-3 text-sm text-danger" role="alert">
            {error}
          </p>
        ) : null}
      </section>
    </Surface>
  );
}
