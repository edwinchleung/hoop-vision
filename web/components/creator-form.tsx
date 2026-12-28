"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useState } from "react";

import { JobProgress } from "@/components/job-progress";
import { LockPreview } from "@/components/lock-preview";
import { ResultPanel } from "@/components/result-panel";
import { cn } from "@/lib/cn";
import {
  jobNeedsLockClick,
  UploadJobSchema,
  type UploadJob,
  type UploadResult,
} from "@/lib/contracts";
import type { NaturalPoint } from "@/lib/click-map";

const VIDEO_ACCEPT = {
  "video/mp4": [".mp4"],
  "video/quicktime": [".mov"],
  "video/x-msvideo": [".avi"],
  "video/x-matroska": [".mkv"],
} as const;

const ACCEPT_LIST = Object.values(VIDEO_ACCEPT).flat().join(",");

type SourceType = "phone" | "broadcast";
type ShootingSide = "right" | "left";

type PreviewState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; url: string; naturalWidth: number; naturalHeight: number }
  | { status: "error"; message: string };

async function fetchPreview(file: File): Promise<{
  url: string;
  naturalWidth: number;
  naturalHeight: number;
}> {
  const form = new FormData();
  form.append("file", file, file.name);
  const response = await fetch("/api/preview", { method: "POST", body: form });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "Preview unavailable for this clip.");
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const dimensions = await loadImageSize(url);
  return { url, ...dimensions };
}

function loadImageSize(url: string): Promise<{
  naturalWidth: number;
  naturalHeight: number;
}> {
  return new Promise((resolve, reject) => {
    const image = new window.Image();
    image.onload = () => {
      resolve({
        naturalWidth: image.naturalWidth,
        naturalHeight: image.naturalHeight,
      });
    };
    image.onerror = () => {
      reject(new Error("Failed to decode preview image"));
    };
    image.src = url;
  });
}

async function startUpload(input: {
  file: File;
  sourceType: SourceType;
  shootingSide: ShootingSide;
  click: NaturalPoint | null;
}): Promise<string> {
  const form = new FormData();
  form.append("file", input.file, input.file.name);
  form.append("source_type", input.sourceType);
  form.append("shooting_side", input.shootingSide);
  if (input.click) {
    form.append("click_x", String(input.click.x));
    form.append("click_y", String(input.click.y));
  }
  const response = await fetch("/api/uploads", { method: "POST", body: form });
  if (response.status === 409) {
    throw new Error("Another upload is already running. Wait for it to finish.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail =
      typeof body === "object" &&
      body !== null &&
      "detail" in body &&
      typeof (body as { detail: unknown }).detail === "string"
        ? (body as { detail: string }).detail
        : "Upload failed";
    throw new Error(detail);
  }
  const payload = (await response.json()) as { job_id?: string };
  if (!payload.job_id) {
    throw new Error("Upload response missing job id");
  }
  return payload.job_id;
}

async function fetchJob(jobId: string): Promise<UploadJob> {
  const response = await fetch(`/api/uploads/${jobId}`, { cache: "no-store" });
  if (!response.ok) {
    throw new Error("Failed to load job status");
  }
  const body: unknown = await response.json();
  const parsed = UploadJobSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Unexpected job payload from API");
  }
  return parsed.data;
}

export function CreatorForm() {
  const [sourceType, setSourceType] = useState<SourceType>("phone");
  const [shootingSide, setShootingSide] = useState<ShootingSide>("right");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<PreviewState>({ status: "idle" });
  const [click, setClick] = useState<NaturalPoint | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);

  const resetPreviewUrl = useCallback((state: PreviewState) => {
    if (state.status === "ready") {
      URL.revokeObjectURL(state.url);
    }
  }, []);

  const selectFile = useCallback(
    (next: File | null) => {
      setPreview((current) => {
        resetPreviewUrl(current);
        return { status: "idle" };
      });
      setClick(null);
      setSubmitError(null);
      setJobId(null);
      if (next) {
        setPreview({ status: "loading" });
      }
      setFile(next);
    },
    [resetPreviewUrl],
  );

  useEffect(() => {
    if (!file) {
      return;
    }
    let cancelled = false;
    void fetchPreview(file)
      .then((data) => {
        if (!cancelled) {
          setPreview({ status: "ready", ...data });
        } else {
          URL.revokeObjectURL(data.url);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          const message =
            error instanceof Error ? error.message : "Preview failed";
          setPreview({ status: "error", message });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [file]);

  useEffect(() => {
    return () => {
      setPreview((current) => {
        resetPreviewUrl(current);
        return current;
      });
    };
  }, [resetPreviewUrl]);

  const uploadMutation = useMutation({
    mutationFn: startUpload,
    onSuccess: (id) => {
      setSubmitError(null);
      setJobId(id);
    },
    onError: (error: Error) => {
      setSubmitError(error.message);
    },
  });

  const jobQuery = useQuery({
    queryKey: ["upload-job", jobId],
    queryFn: () => fetchJob(jobId!),
    enabled: jobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === "succeeded" || status === "failed") {
        return false;
      }
      return 800;
    },
  });

  const onDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) {
      selectFile(dropped);
    }
  };

  const submitDisabled =
    !file || uploadMutation.isPending || jobQuery.isFetching;

  const activeJob = jobQuery.data;
  const result: UploadResult | null =
    activeJob?.status === "succeeded" ? (activeJob.result ?? null) : null;
  const lockClickRequired =
    activeJob?.status === "failed" &&
    jobNeedsLockClick(activeJob.error);
  const showProgress =
    uploadMutation.isPending ||
    (jobId !== null &&
      activeJob &&
      (activeJob.status === "queued" ||
        activeJob.status === "running" ||
        activeJob.status === "failed"));

  const previewReady = preview.status === "ready";

  return (
    <div className="space-y-8">
      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-court-cream">
          Source type
        </legend>
        <div className="flex flex-wrap gap-2">
          {(["phone", "broadcast"] as const).map((value) => (
            <ChoiceChip
              key={value}
              label={value}
              selected={sourceType === value}
              onSelect={() => {
                setSourceType(value);
              }}
            />
          ))}
        </div>
      </fieldset>

      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-court-cream">
          Shooting side
        </legend>
        <div className="flex flex-wrap gap-2">
          {(["right", "left"] as const).map((value) => (
            <ChoiceChip
              key={value}
              label={value}
              selected={shootingSide === value}
              onSelect={() => {
                setShootingSide(value);
              }}
            />
          ))}
        </div>
      </fieldset>

      <div
        onDragOver={(event) => {
          event.preventDefault();
        }}
        onDrop={onDrop}
        className="rounded-xl border border-dashed border-court-line/40 bg-court-wood/30 px-4 py-8 text-center"
      >
        <label className="flex cursor-pointer flex-col items-center gap-2">
          <span className="text-sm font-medium text-court-cream">
            Drop a clip or browse
          </span>
          <span className="text-xs text-court-muted">mp4, mov, avi, mkv</span>
          <input
            type="file"
            accept={ACCEPT_LIST}
            className="sr-only"
            onChange={(event) => {
              const picked = event.target.files?.[0] ?? null;
              selectFile(picked);
            }}
          />
        </label>
        {file ? (
          <p className="mt-3 text-sm text-court-muted" role="status">
            Selected: {file.name}
          </p>
        ) : null}
      </div>

      {preview.status === "loading" ? (
        <p className="text-sm text-court-muted" role="status">
          Loading first-frame preview…
        </p>
      ) : null}
      {preview.status === "error" ? (
        <p className="text-sm text-amber-200" role="status">
          {preview.message} You can still run processing if lock is not
          required.
        </p>
      ) : null}
      {previewReady ? (
        <LockPreview
          previewUrl={preview.url}
          naturalWidth={preview.naturalWidth}
          naturalHeight={preview.naturalHeight}
          click={click}
          onClickPoint={setClick}
          needsClickHint={lockClickRequired}
        />
      ) : null}

      <h2 id="playback-heading" className="sr-only">
        Playback results
      </h2>
      {submitError ? (
        <p className="text-sm text-red-300" role="alert">
          {submitError}
        </p>
      ) : null}

      <button
        type="button"
        disabled={submitDisabled}
        onClick={() => {
          if (!file) {
            return;
          }
          uploadMutation.mutate({
            file,
            sourceType,
            shootingSide,
            click,
          });
        }}
        className={cn(
          "w-full rounded-xl bg-court-accent px-4 py-3 text-sm font-semibold text-court-floor sm:w-auto",
          "disabled:cursor-not-allowed disabled:opacity-50",
          "outline-none focus-visible:ring-2 focus-visible:ring-court-cream focus-visible:ring-offset-2 focus-visible:ring-offset-court-floor",
        )}
      >
        {uploadMutation.isPending ? "Starting upload…" : "Process clip"}
      </button>

      {showProgress && activeJob ? (
        <JobProgress
          status={activeJob.status}
          stage={activeJob.stage}
          error={activeJob.status === "failed" ? activeJob.error : null}
        />
      ) : null}

      {result ? <ResultPanel result={result} /> : null}
    </div>
  );
}

function ChoiceChip({
  label,
  selected,
  onSelect,
}: {
  label: string;
  selected: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onSelect}
      className={cn(
        "rounded-full px-4 py-2 text-sm capitalize",
        selected
          ? "bg-court-accent text-court-floor"
          : "bg-court-line/10 text-court-cream ring-1 ring-court-line/25",
        "outline-none focus-visible:ring-2 focus-visible:ring-court-accent",
      )}
      aria-pressed={selected}
    >
      {label}
    </button>
  );
}