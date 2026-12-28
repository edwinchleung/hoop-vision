"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useState } from "react";

import { JobProgress } from "@/components/job-progress";
import { LockPreview } from "@/components/lock-preview";
import { ResultPanel } from "@/components/result-panel";
import { Button } from "@/components/ui/button";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { StatusBanner } from "@/components/ui/status-banner";
import { Surface } from "@/components/ui/surface";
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

const SOURCE_OPTIONS = [
  { value: "phone", label: "phone" },
  { value: "broadcast", label: "broadcast" },
] as const;

const SIDE_OPTIONS = [
  { value: "right", label: "right" },
  { value: "left", label: "left" },
] as const;

type PreviewState =
  | { status: "idle" }
  | { status: "loading" }
  | {
      status: "ready";
      url: string;
      naturalWidth: number;
      naturalHeight: number;
      frameCount: number;
    }
  | { status: "error"; message: string };

async function fetchPreview(
  file: File,
  frameIndex: number,
): Promise<{
  url: string;
  naturalWidth: number;
  naturalHeight: number;
  frameCount: number;
}> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("frame", String(frameIndex));
  const response = await fetch("/api/preview", { method: "POST", body: form });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "Preview unavailable for this clip.");
  }
  const frameCountHeader = response.headers.get("x-frame-count");
  const frameCount = frameCountHeader ? Number(frameCountHeader) : 1;
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const dimensions = await loadImageSize(url);
  return {
    url,
    ...dimensions,
    frameCount: Number.isFinite(frameCount) && frameCount > 0 ? frameCount : 1,
  };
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
  clickFrame: number;
  jerseyNumber: string;
}): Promise<string> {
  const form = new FormData();
  form.append("file", input.file, input.file.name);
  form.append("source_type", input.sourceType);
  form.append("shooting_side", input.shootingSide);
  if (input.click) {
    form.append("click_x", String(input.click.x));
    form.append("click_y", String(input.click.y));
    form.append("click_frame", String(input.clickFrame));
  }
  const jerseyText = input.jerseyNumber.trim();
  if (jerseyText !== "") {
    form.append("jersey_number", jerseyText);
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
  const [previewFrame, setPreviewFrame] = useState(0);
  const [click, setClick] = useState<NaturalPoint | null>(null);
  const [jerseyNumber, setJerseyNumber] = useState("");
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
      setPreviewFrame(0);
      setJerseyNumber("");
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
    void fetchPreview(file, previewFrame)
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
  }, [file, previewFrame]);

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
  const showSetup = result === null;

  return (
    <div className="space-y-8">
      {showSetup ? (
        <div className="space-y-8">
          <div className="flex flex-col gap-6 sm:flex-row sm:flex-wrap">
            <SegmentedControl
              label="Source type"
              value={sourceType}
              options={SOURCE_OPTIONS}
              onChange={setSourceType}
            />
            <SegmentedControl
              label="Shooting side"
              value={shootingSide}
              options={SIDE_OPTIONS}
              onChange={setShootingSide}
            />
          </div>

          <div
            onDragOver={(event) => {
              event.preventDefault();
            }}
            onDrop={onDrop}
            className="rounded-xl border border-dashed border-line bg-surface px-6 py-12 text-center"
          >
            <label className="flex cursor-pointer flex-col items-center gap-2">
              <span className="text-base font-medium text-ink">
                Drop a clip or browse
              </span>
              <span className="text-sm text-muted">mp4, mov, avi, mkv</span>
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
              <p className="mt-4 text-sm text-muted" role="status">
                Selected: {file.name}
              </p>
            ) : null}
          </div>

          {preview.status === "loading" ? (
            <p className="text-sm text-muted" role="status">
              Loading first-frame preview…
            </p>
          ) : null}
          {preview.status === "error" ? (
            <StatusBanner tone="warning">
              {preview.message} You can still run processing if lock is not
              required.
            </StatusBanner>
          ) : null}
          {previewReady ? (
            <LockPreview
              previewUrl={preview.url}
              naturalWidth={preview.naturalWidth}
              naturalHeight={preview.naturalHeight}
              click={click}
              onClickPoint={setClick}
              frameIndex={previewFrame}
              frameCount={preview.frameCount}
              onFrameIndexChange={(nextFrame) => {
                setPreviewFrame(nextFrame);
                setClick(null);
                setPreview((current) => {
                  resetPreviewUrl(current);
                  return { status: "loading" };
                });
              }}
              needsClickHint={lockClickRequired}
            />
          ) : null}

          <div className="flex max-w-xs flex-col gap-1">
            <label htmlFor="jersey-number" className="text-sm font-medium text-ink">
              Jersey number (optional)
            </label>
            <input
              id="jersey-number"
              type="number"
              min={0}
              max={99}
              inputMode="numeric"
              placeholder="0–99"
              value={jerseyNumber}
              onChange={(event) => {
                setJerseyNumber(event.target.value);
              }}
              className="rounded-lg border border-line bg-surface px-3 py-2 text-sm text-ink"
            />
          </div>

          <h2 id="playback-heading" className="sr-only">
            Playback results
          </h2>
          {submitError ? (
            <StatusBanner tone="danger">{submitError}</StatusBanner>
          ) : null}

          <Button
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
                clickFrame: previewFrame,
                jerseyNumber,
              });
            }}
            className="w-full sm:w-auto"
          >
            {uploadMutation.isPending ? "Starting upload…" : "Process clip"}
          </Button>
        </div>
      ) : (
        <Surface className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-sm font-medium text-ink">
              {file?.name ?? "Processed clip"}
            </p>
            <p className="mt-1 text-sm text-muted">
              {sourceType} · {shootingSide}
            </p>
          </div>
          <Button
            variant="secondary"
            onClick={() => {
              selectFile(null);
            }}
          >
            New clip
          </Button>
        </Surface>
      )}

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
