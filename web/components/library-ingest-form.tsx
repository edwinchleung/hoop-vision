"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { LockPreview } from "@/components/lock-preview";
import { Button } from "@/components/ui/button";
import { Field } from "@/components/ui/field";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { StatusBanner } from "@/components/ui/status-banner";
import { Surface } from "@/components/ui/surface";
import type { NaturalPoint } from "@/lib/click-map";
import { fetchLibraryList, fetchStatus } from "@/lib/client-api";
import { cn } from "@/lib/cn";
import {
  LibraryIngestJobSchema,
  type LibraryIngestJob,
  type LibraryIngestResult,
} from "@/lib/contracts";
import { resolvePlayerId } from "@/lib/player-id";
import { fetchPreview, type PreviewFrame } from "@/lib/preview";

type SourceType = "broadcast" | "phone";
type ShootingSide = "right" | "left";

const SOURCE_OPTIONS = [
  { value: "broadcast", label: "broadcast" },
  { value: "phone", label: "phone" },
] as const;

const SIDE_OPTIONS = [
  { value: "right", label: "right" },
  { value: "left", label: "left" },
] as const;

const PLAYER_FIELDS = [
  { name: "player_name", label: "Player name", required: true },
  { name: "source_url", label: "Source URL", required: false },
  { name: "provenance", label: "Provenance", required: false },
] as const;

type PlayerFields = Record<(typeof PLAYER_FIELDS)[number]["name"], string>;

const EMPTY_PLAYER: PlayerFields = {
  player_name: "",
  source_url: "",
  provenance: "",
};

const INPUT_CLASS =
  "min-h-10 rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-ink outline-none focus-visible:ring-2 focus-visible:ring-accent";

type SelectedClip = {
  id: number;
  file: File;
  frameIndex: number;
  click: NaturalPoint | null;
  jerseyNumber: string;
  teamColor: string;
};

type ClipCues = {
  click_x?: number;
  click_y?: number;
  click_frame?: number;
  jersey_number?: number;
  team_color?: string;
};

type PreviewState =
  | { status: "loading" }
  | ({ status: "ready" } & PreviewFrame)
  | { status: "error"; message: string };

function clipCues(clip: SelectedClip): ClipCues {
  const cues: ClipCues = {};
  if (clip.click) {
    cues.click_x = clip.click.x;
    cues.click_y = clip.click.y;
    cues.click_frame = clip.frameIndex;
  }
  const jersey = clip.jerseyNumber.trim();
  if (jersey !== "") {
    cues.jersey_number = Number(jersey);
  }
  const teamColor = clip.teamColor.trim();
  if (teamColor !== "") {
    cues.team_color = teamColor;
  }
  return cues;
}

function missingPlayerField(player: PlayerFields): string | null {
  const missing = PLAYER_FIELDS.find(
    (field) => field.required && player[field.name].trim() === "",
  );
  if (missing) {
    return `${missing.label} is required.`;
  }
  if (player.source_url.trim() === "" && player.provenance.trim() === "") {
    return "Enter a source URL or provenance.";
  }
  return null;
}

async function startIngest(input: {
  player: PlayerFields;
  sourceType: SourceType;
  shootingSide: ShootingSide;
  clips: SelectedClip[];
}): Promise<string> {
  const form = new FormData();
  for (const clip of input.clips) {
    form.append("files", clip.file, clip.file.name);
  }
  for (const { name } of PLAYER_FIELDS) {
    form.append(name, input.player[name].trim());
  }
  form.append("source_type", input.sourceType);
  form.append("shooting_side", input.shootingSide);
  form.append("clips", JSON.stringify(input.clips.map(clipCues)));

  const response = await fetch("/api/library/ingest", { method: "POST", body: form });
  if (response.status === 409) {
    throw new Error(
      "Another upload or ingest is already running. Wait for it to finish.",
    );
  }
  const body = (await response.json().catch(() => null)) as {
    job_id?: unknown;
    detail?: unknown;
  } | null;
  if (!response.ok) {
    throw new Error(
      typeof body?.detail === "string" ? body.detail : "Library ingest failed",
    );
  }
  if (typeof body?.job_id !== "string") {
    throw new Error("Ingest response missing job id");
  }
  return body.job_id;
}

class MissingIngestJobError extends Error {}

async function fetchIngestJob(jobId: string): Promise<LibraryIngestJob> {
  const response = await fetch(`/api/library/ingest/${jobId}`, { cache: "no-store" });
  if (response.status === 404) {
    throw new MissingIngestJobError("Ingest job is no longer available.");
  }
  if (!response.ok) {
    throw new Error("Failed to load ingest job status");
  }
  const parsed = LibraryIngestJobSchema.safeParse(await response.json());
  if (!parsed.success) {
    throw new Error("Unexpected ingest job payload from API");
  }
  return parsed.data;
}

function clipsToRetry(clips: SelectedClip[], result: LibraryIngestResult): SelectedClip[] {
  return clips.filter((_, index) => {
    const status = result.uploaded_statuses[index];
    return status === "failed" || status === "rejected";
  });
}

function ClipPreview({
  clip,
  onChange,
}: {
  clip: SelectedClip;
  onChange: (patch: Partial<SelectedClip>) => void;
}) {
  const { file, frameIndex } = clip;
  const [preview, setPreview] = useState<PreviewState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    let loadedUrl: string | null = null;
    fetchPreview(file, frameIndex)
      .then((frame) => {
        if (cancelled) {
          URL.revokeObjectURL(frame.url);
          return;
        }
        loadedUrl = frame.url;
        setPreview({ status: "ready", ...frame });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          const message = error instanceof Error ? error.message : "Preview failed";
          setPreview({ status: "error", message });
        }
      });
    return () => {
      cancelled = true;
      if (loadedUrl) {
        URL.revokeObjectURL(loadedUrl);
      }
    };
  }, [file, frameIndex]);

  if (preview.status === "loading") {
    return (
      <p className="text-sm text-muted" role="status">
        Loading preview…
      </p>
    );
  }
  if (preview.status === "error") {
    return (
      <StatusBanner tone="warning">
        {preview.message} You can still ingest this clip without a lock click.
      </StatusBanner>
    );
  }
  return (
    <LockPreview
      previewUrl={preview.url}
      naturalWidth={preview.naturalWidth}
      naturalHeight={preview.naturalHeight}
      click={clip.click}
      onClickPoint={(click) => {
        onChange({ click });
      }}
      frameIndex={frameIndex}
      frameCount={preview.frameCount}
      onFrameIndexChange={(nextFrame) => {
        setPreview({ status: "loading" });
        onChange({ frameIndex: nextFrame, click: null });
      }}
    />
  );
}

function IngestOutcomes({ result }: { result: LibraryIngestResult }) {
  const clean = result.library_written && result.failed === 0 && result.rejected === 0;
  return (
    <section aria-labelledby="ingest-outcomes-heading" className="space-y-3">
      <h3 id="ingest-outcomes-heading" className="text-base font-semibold text-ink">
        Ingest results
      </h3>
      <StatusBanner tone={clean ? "success" : "warning"}>
        {result.library_written
          ? "Library rebuilt from accepted ingest records."
          : "Library index was not written."}{" "}
        {result.accepted} accepted · {result.rejected} rejected · {result.skipped}{" "}
        skipped · {result.failed} failed
      </StatusBanner>
      <ul className="divide-y divide-line rounded-lg border border-line">
        {result.clips.map((clip, index) => (
          <li key={`${index}/${clip.player_id}/${clip.clip_stem}`} className="px-3 py-2 text-sm">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-mono text-ink">
                {clip.player_id}/{clip.clip_stem}
              </span>
              <span className="font-medium capitalize text-ink">{clip.status}</span>
            </div>
            {clip.shot_id ? (
              <p className="mt-1 font-mono text-xs text-muted">{clip.shot_id}</p>
            ) : null}
            {clip.reason ? <p className="mt-1 text-muted">{clip.reason}</p> : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Upload one player's mp4 clips and follow the library ingest job. */
export function LibraryIngestForm() {
  const queryClient = useQueryClient();
  const [player, setPlayer] = useState<PlayerFields>(EMPTY_PLAYER);
  const [sourceType, setSourceType] = useState<SourceType>("broadcast");
  const [shootingSide, setShootingSide] = useState<ShootingSide>("right");
  const [clips, setClips] = useState<SelectedClip[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const nextClipId = useRef(0);
  const [formError, setFormError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [clearedJobId, setClearedJobId] = useState<string | null>(null);

  const statusQuery = useQuery({
    queryKey: ["settings-status"],
    queryFn: () => fetchStatus(),
  });

  const libraryQuery = useQuery({
    queryKey: ["library"],
    queryFn: () => fetchLibraryList(),
  });

  const ingestMutation = useMutation({
    mutationFn: startIngest,
    onSuccess: setJobId,
  });

  const jobQuery = useQuery({
    queryKey: ["library-ingest-job", jobId],
    queryFn: () => fetchIngestJob(jobId!),
    enabled: jobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (
        status === "succeeded" ||
        status === "failed" ||
        query.state.error instanceof MissingIngestJobError
      ) {
        return false;
      }
      return 800;
    },
  });

  const activeJob = jobQuery.data;
  const jobMissing = jobQuery.error instanceof MissingIngestJobError;
  const jobActive =
    jobId !== null &&
    !jobMissing &&
    (activeJob === undefined ||
      activeJob.status === "queued" ||
      activeJob.status === "running");
  const result = activeJob?.status === "succeeded" ? activeJob.result : null;
  const libraryWritten = result?.library_written === true;

  if (result && jobId !== clearedJobId) {
    const retry = clipsToRetry(clips, result);
    setClearedJobId(jobId);
    setClips(retry);
    setActiveId(retry[0]?.id ?? null);
  }

  useEffect(() => {
    if (libraryWritten) {
      void queryClient.invalidateQueries({ queryKey: ["library"] });
    }
  }, [libraryWritten, queryClient]);

  const activeClip = clips.find((clip) => clip.id === activeId) ?? clips[0];
  const busy = ingestMutation.isPending || jobActive;
  const errorMessage = formError ?? ingestMutation.error?.message ?? null;
  const derivedPlayerId = resolvePlayerId(
    player.player_name,
    libraryQuery.data?.players ?? [],
  );

  const addFiles = (files: FileList | null) => {
    if (busy) {
      return;
    }
    const picked = Array.from(files ?? []);
    const accepted = picked.filter((file) => file.name.toLowerCase().endsWith(".mp4"));
    setFormError(
      accepted.length < picked.length ? "Only .mp4 clips can be added." : null,
    );
    if (accepted.length === 0) {
      return;
    }
    const added = accepted.map((file) => ({
      id: nextClipId.current++,
      file,
      frameIndex: 0,
      click: null,
      jerseyNumber: "",
      teamColor: "",
    }));
    setClips((current) => [...current, ...added]);
    setActiveId(added[0].id);
  };

  const updateClip = (id: number, patch: Partial<SelectedClip>) => {
    setClips((current) =>
      current.map((clip) => (clip.id === id ? { ...clip, ...patch } : clip)),
    );
  };

  const submit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy || clips.length === 0) {
      return;
    }
    ingestMutation.reset();
    const missing = missingPlayerField(player);
    setFormError(missing);
    if (missing) {
      return;
    }
    setJobId(null);
    ingestMutation.mutate({ player, sourceType, shootingSide, clips });
  };

  return (
    <Surface className="mb-8 space-y-6 sm:p-6">
      <section aria-labelledby="add-clips-heading" className="space-y-6">
        <div>
          <h2 id="add-clips-heading" className="text-lg font-semibold text-ink">
            Add clips
          </h2>
          <p className="mt-1 text-sm text-muted">
            Upload pre-trimmed jumpshot clips for one player. Submit a separate
            batch for each player.
          </p>
        </div>

        {statusQuery.data?.fixture ? (
          <StatusBanner tone="warning">
            Fixture mode ingest writes synthetic shots into the configured data root
            and rebuilds its library index. Use a separate HOOP_DATA_ROOT for manual
            fixture ingest.
          </StatusBanner>
        ) : null}

        <form noValidate onSubmit={submit} className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2">
            {PLAYER_FIELDS.map((field) => (
              <Field
                key={field.name}
                id={`ingest-${field.name}`}
                label={field.required ? `${field.label} (required)` : field.label}
              >
                <input
                  id={`ingest-${field.name}`}
                  name={field.name}
                  type="text"
                  required={field.required}
                  value={player[field.name]}
                  onChange={(event) => {
                    const { value } = event.target;
                    setPlayer((current) => ({ ...current, [field.name]: value }));
                  }}
                  className={INPUT_CLASS}
                />
              </Field>
            ))}
          </div>
          {derivedPlayerId !== "" ? (
            <p className="text-sm text-muted">
              Player ID:{" "}
              <span className="font-mono text-ink">{derivedPlayerId}</span>
            </p>
          ) : null}
          <p className="text-sm text-muted">
            Provide at least one of source URL or provenance.
          </p>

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
            onDrop={(event) => {
              event.preventDefault();
              addFiles(event.dataTransfer.files);
            }}
            className={cn(
              "rounded-xl border border-dashed border-line bg-canvas px-6 py-10 text-center focus-within:ring-2 focus-within:ring-accent",
              busy && "opacity-50",
            )}
          >
            <label
              className={cn(
                "flex flex-col items-center gap-2",
                busy ? "cursor-not-allowed" : "cursor-pointer",
              )}
            >
              <span className="text-base font-medium text-ink">
                Drop clips or browse
              </span>
              <span className="text-sm text-muted">One or more .mp4 files</span>
              <input
                type="file"
                multiple
                accept=".mp4,video/mp4"
                disabled={busy}
                className="sr-only"
                onChange={(event) => {
                  addFiles(event.target.files);
                  event.target.value = "";
                }}
              />
            </label>
          </div>

          {activeClip ? (
            <fieldset disabled={busy} className="min-w-0 space-y-4 disabled:opacity-50">
              <div className="flex flex-wrap items-center justify-between gap-3">
                {clips.length > 1 ? (
                  <div role="group" aria-label="Selected clips" className="flex flex-wrap gap-2">
                    {clips.map((clip) => (
                      <button
                        key={clip.id}
                        type="button"
                        aria-pressed={clip.id === activeClip.id}
                        onClick={() => {
                          setActiveId(clip.id);
                        }}
                        className={cn(
                          "min-h-10 rounded-lg border px-3 text-sm font-medium outline-none focus-visible:ring-2 focus-visible:ring-accent",
                          clip.id === activeClip.id
                            ? "border-accent bg-accent text-white"
                            : "border-line bg-surface text-ink hover:bg-canvas",
                        )}
                      >
                        {clip.file.name}
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-muted" role="status">
                    Selected: {activeClip.file.name}
                  </p>
                )}
                <Button
                  variant="ghost"
                  onClick={() => {
                    setClips((current) =>
                      current.filter((clip) => clip.id !== activeClip.id),
                    );
                  }}
                >
                  Remove clip
                </Button>
              </div>

              <ClipPreview
                key={activeClip.id}
                clip={activeClip}
                onChange={(patch) => {
                  updateClip(activeClip.id, patch);
                }}
              />

              <div className="grid gap-4 sm:grid-cols-2">
                <Field id="ingest-jersey" label="Jersey number (optional)">
                  <input
                    id="ingest-jersey"
                    type="number"
                    min={0}
                    max={99}
                    inputMode="numeric"
                    placeholder="0–99"
                    value={activeClip.jerseyNumber}
                    onChange={(event) => {
                      updateClip(activeClip.id, { jerseyNumber: event.target.value });
                    }}
                    className={INPUT_CLASS}
                  />
                </Field>
                <Field id="ingest-team-color" label="Team color (optional)">
                  <input
                    id="ingest-team-color"
                    type="text"
                    placeholder="home, away, or #RRGGBB"
                    value={activeClip.teamColor}
                    onChange={(event) => {
                      updateClip(activeClip.id, { teamColor: event.target.value });
                    }}
                    className={INPUT_CLASS}
                  />
                </Field>
              </div>
            </fieldset>
          ) : null}

          <StatusBanner tone="warning">
            A successful ingest rebuilds the library from accepted ingest records
            only.
          </StatusBanner>

          {errorMessage ? <StatusBanner tone="danger">{errorMessage}</StatusBanner> : null}

          <Button
            type="submit"
            disabled={clips.length === 0 || busy}
            className="w-full sm:w-auto"
          >
            {ingestMutation.isPending
              ? "Uploading clips…"
              : jobActive
                ? "Ingesting…"
                : "Ingest clips"}
          </Button>
        </form>

        {jobActive ? (
          <StatusBanner tone="info">
            {activeJob?.status === "running"
              ? `Ingest running — ${activeJob.stage}`
              : "Ingest queued…"}
          </StatusBanner>
        ) : null}
        {jobActive && jobQuery.isError ? (
          <StatusBanner tone="warning">{jobQuery.error.message}. Retrying…</StatusBanner>
        ) : null}
        {jobMissing ? (
          <StatusBanner tone="danger">{jobQuery.error?.message}</StatusBanner>
        ) : null}
        {activeJob?.status === "failed" ? (
          <StatusBanner tone="danger">
            Ingest failed: {activeJob.error ?? "unknown error"}
          </StatusBanner>
        ) : null}
        {result ? <IngestOutcomes result={result} /> : null}
      </section>
    </Surface>
  );
}
