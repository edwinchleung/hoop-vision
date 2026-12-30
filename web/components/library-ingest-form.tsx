"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import { ClipRangeList } from "@/components/clip-range-list";
import { ClipTimeline } from "@/components/clip-timeline";
import { ClipVideoStage } from "@/components/clip-video-stage";
import { ParticleField } from "@/components/particle-field";
import {
  ShooterSkeletonBox,
  type ShooterScenePose,
} from "@/components/shooter-skeleton-box";
import { Button } from "@/components/ui/button";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { StatusBanner } from "@/components/ui/status-banner";
import type { NaturalPoint } from "@/lib/click-map";
import {
  addClipRange,
  clampRange,
  clearClickOutsideRange,
  defaultAddedRange,
  deleteClipRange,
  frameInRange,
  rangesClickOutside,
  rangesMissingClick,
  type EditableClipRange,
} from "@/lib/clip-ranges";
import { fetchLibraryList, fetchStatus } from "@/lib/client-api";
import { cn } from "@/lib/cn";
import {
  LibraryIngestJobSchema,
  LibraryProposeJobSchema,
  LibrarySceneCutsJobSchema,
  type LibraryIngestJob,
  type LibraryIngestResult,
  type LibraryProposeJob,
  type LibrarySceneCutsJob,
} from "@/lib/contracts";
import {
  clipBelongsToScene,
  mergeSceneProposeRanges,
  type SceneSpan,
} from "@/lib/library-scenes";
import { resolvePlayerId } from "@/lib/player-id";
import { fetchClipTiming } from "@/lib/preview";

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

const SCENE_CUTS_BUSY_RETRY_MS = 2_000;

const BUSY_CONFLICT =
  "Another upload or ingest is already running. Wait for it to finish.";

type SourceClick = NaturalPoint & { frame: number };

type TimingState =
  | { status: "loading" }
  | { status: "ready"; fps: number; frameCount: number }
  | { status: "error"; message: string };

type HighlightSource = {
  id: number;
  file: File;
  objectUrl: string;
  timing: TimingState;
  sceneCutsJobId: string | null;
  appliedSceneCutsJobId: string | null;
  scenes: SceneSpan[];
  selectedSceneIndex: number | null;
  sceneClick: SourceClick | null;
  ranges: EditableClipRange[];
  selectedRangeId: number | null;
  frameIndex: number;
  pose: ShooterScenePose | null;
};

type RangePayload = {
  start_frame: number;
  end_frame: number;
  click_x: number;
  click_y: number;
  click_frame: number;
  jersey_number?: number;
  team_color?: string;
};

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

function rangePayload(range: EditableClipRange): RangePayload | null {
  if (!range.click) {
    return null;
  }
  const payload: RangePayload = {
    start_frame: range.startFrame,
    end_frame: range.endFrame,
    click_x: range.click.x,
    click_y: range.click.y,
    click_frame: range.click.frame,
  };
  const jersey = range.jerseyNumber.trim();
  if (jersey !== "") {
    payload.jersey_number = Number(jersey);
  }
  const teamColor = range.teamColor.trim();
  if (teamColor !== "") {
    payload.team_color = teamColor;
  }
  return payload;
}

async function readJobId(response: Response, fallback: string): Promise<string> {
  if (response.status === 409) {
    throw new Error(BUSY_CONFLICT);
  }
  const body = (await response.json().catch(() => null)) as {
    job_id?: unknown;
    detail?: unknown;
  } | null;
  if (!response.ok) {
    throw new Error(typeof body?.detail === "string" ? body.detail : fallback);
  }
  if (typeof body?.job_id !== "string") {
    throw new Error("Job response missing job id");
  }
  return body.job_id;
}

async function startSceneCuts(file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file, file.name);
  const response = await fetch("/api/library/scene-cuts", {
    method: "POST",
    body: form,
  });
  return readJobId(response, "Camera-cut scan failed");
}

async function startPropose(input: {
  file: File;
  sourceType: SourceType;
  shootingSide: ShootingSide;
  click: SourceClick;
  sceneStart: number;
  sceneEnd: number;
  jerseyNumber: string;
  teamColor: string;
}): Promise<string> {
  const form = new FormData();
  form.append("file", input.file, input.file.name);
  form.append("source_type", input.sourceType);
  form.append("shooting_side", input.shootingSide);
  form.append("click_x", String(input.click.x));
  form.append("click_y", String(input.click.y));
  form.append("click_frame", String(input.click.frame));
  form.append("scene_start", String(input.sceneStart));
  form.append("scene_end", String(input.sceneEnd));
  const jersey = input.jerseyNumber.trim();
  if (jersey !== "") {
    form.append("jersey_number", jersey);
  }
  const teamColor = input.teamColor.trim();
  if (teamColor !== "") {
    form.append("team_color", teamColor);
  }
  const response = await fetch("/api/library/propose-clips", {
    method: "POST",
    body: form,
  });
  return readJobId(response, "Find shots failed");
}

async function startIngest(input: {
  player: PlayerFields;
  sourceType: SourceType;
  shootingSide: ShootingSide;
  source: HighlightSource;
}): Promise<string> {
  const ranges = input.source.ranges.map(rangePayload);
  if (ranges.some((range) => range === null)) {
    throw new Error("Click the shooter on every clip before ingest.");
  }
  if (rangesClickOutside(input.source.ranges)) {
    throw new Error("Click the shooter on a frame inside every clip before ingest.");
  }
  const form = new FormData();
  form.append("files", input.source.file, input.source.file.name);
  for (const { name } of PLAYER_FIELDS) {
    form.append(name, input.player[name].trim());
  }
  form.append("source_type", input.sourceType);
  form.append("shooting_side", input.shootingSide);
  form.append("ranges", JSON.stringify(ranges));

  const response = await fetch("/api/library/ingest", { method: "POST", body: form });
  return readJobId(response, "Library ingest failed");
}

class MissingJobError extends Error {}

async function fetchIngestJob(jobId: string): Promise<LibraryIngestJob> {
  const response = await fetch(`/api/library/ingest/${jobId}`, { cache: "no-store" });
  if (response.status === 404) {
    throw new MissingJobError("Ingest job is no longer available.");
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

async function fetchSceneCutsJob(jobId: string): Promise<LibrarySceneCutsJob> {
  const response = await fetch(`/api/library/scene-cuts/${jobId}`, {
    cache: "no-store",
  });
  if (response.status === 404) {
    throw new MissingJobError("Camera-cut job is no longer available.");
  }
  if (!response.ok) {
    throw new Error("Failed to load camera-cut job status");
  }
  const parsed = LibrarySceneCutsJobSchema.safeParse(await response.json());
  if (!parsed.success) {
    throw new Error("Unexpected camera-cut job payload from API");
  }
  return parsed.data;
}

async function fetchProposeJob(jobId: string): Promise<LibraryProposeJob> {
  const response = await fetch(`/api/library/propose-clips/${jobId}`, {
    cache: "no-store",
  });
  if (response.status === 404) {
    throw new MissingJobError("Find shots job is no longer available.");
  }
  if (!response.ok) {
    throw new Error("Failed to load find shots job status");
  }
  const parsed = LibraryProposeJobSchema.safeParse(await response.json());
  if (!parsed.success) {
    throw new Error("Unexpected find shots job payload from API");
  }
  return parsed.data;
}

function ingestKeptSource(result: LibraryIngestResult): boolean {
  return result.uploaded_statuses.every(
    (status) => status === "accepted" || status === "skipped",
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

/** Upload highlight reels, mark shot ranges, and ingest locked clips. */
export function LibraryIngestForm() {
  const queryClient = useQueryClient();
  const [player, setPlayer] = useState<PlayerFields>(EMPTY_PLAYER);
  const [sourceType, setSourceType] = useState<SourceType>("broadcast");
  const [shootingSide, setShootingSide] = useState<ShootingSide>("right");
  const [sources, setSources] = useState<HighlightSource[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const nextSourceId = useRef(0);
  const activeIdRef = useRef(activeId);
  const sceneCutsKickoffRef = useRef<Set<number>>(new Set());
  const sceneCutsBusyRetryRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sceneCutsBusyRetryIdRef = useRef<number | null>(null);
  const [sceneCutsRetryTick, setSceneCutsRetryTick] = useState(0);
  const [sceneCutsBusyRetryId, setSceneCutsBusyRetryId] = useState<number | null>(
    null,
  );
  const [sceneCutsStartInflight, setSceneCutsStartInflight] = useState<number | null>(
    null,
  );
  const [formError, setFormError] = useState<string | null>(null);
  const [emptyFind, setEmptyFind] = useState(false);
  const [ingestJobId, setIngestJobId] = useState<string | null>(null);
  const [proposeJobId, setProposeJobId] = useState<string | null>(null);
  const [sceneCutsStartError, setSceneCutsStartError] = useState<string | null>(null);
  const [clearedIngestJobId, setClearedIngestJobId] = useState<string | null>(null);
  const [appliedProposeJobId, setAppliedProposeJobId] = useState<string | null>(null);
  const [proposeSceneCapture, setProposeSceneCapture] = useState<{
    sourceId: number;
    scene: SceneSpan;
  } | null>(null);
  const objectUrlsRef = useRef<string[]>([]);

  const selectActiveSource = (id: number | null) => {
    setActiveId(id);
    setSceneCutsStartError(null);
  };

  useEffect(() => {
    activeIdRef.current = activeId;
  }, [activeId]);

  useEffect(() => {
    const kickoffIds = sceneCutsKickoffRef.current;
    return () => {
      if (sceneCutsBusyRetryRef.current !== null) {
        clearTimeout(sceneCutsBusyRetryRef.current);
        sceneCutsBusyRetryRef.current = null;
      }
      const pendingId = sceneCutsBusyRetryIdRef.current;
      if (pendingId !== null) {
        kickoffIds.delete(pendingId);
        sceneCutsBusyRetryIdRef.current = null;
        setSceneCutsBusyRetryId(null);
      }
    };
  }, [activeId]);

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
    onSuccess: setIngestJobId,
  });

  const proposeMutation = useMutation({
    mutationFn: startPropose,
    onSuccess: setProposeJobId,
  });

  const ingestJobQuery = useQuery({
    queryKey: ["library-ingest-job", ingestJobId],
    queryFn: () => fetchIngestJob(ingestJobId!),
    enabled: ingestJobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (
        status === "succeeded" ||
        status === "failed" ||
        query.state.error instanceof MissingJobError
      ) {
        return false;
      }
      return 800;
    },
  });

  const proposeJobQuery = useQuery({
    queryKey: ["library-propose-job", proposeJobId],
    queryFn: () => fetchProposeJob(proposeJobId!),
    enabled: proposeJobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (
        status === "succeeded" ||
        status === "failed" ||
        query.state.error instanceof MissingJobError
      ) {
        return false;
      }
      return 800;
    },
  });

  const activeSource = sources.find((source) => source.id === activeId) ?? sources[0];

  const activeSceneCutsJobId = activeSource?.sceneCutsJobId ?? null;

  const pendingSceneCutsJobId =
    sources.find(
      (source) =>
        source.sceneCutsJobId !== null &&
        source.appliedSceneCutsJobId !== source.sceneCutsJobId,
    )?.sceneCutsJobId ?? null;

  const sceneCutsJobQuery = useQuery({
    queryKey: ["library-scene-cuts-job", activeSceneCutsJobId],
    queryFn: () => fetchSceneCutsJob(activeSceneCutsJobId!),
    enabled: activeSceneCutsJobId !== null,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (
        status === "succeeded" ||
        status === "failed" ||
        query.state.error instanceof MissingJobError
      ) {
        return false;
      }
      return 800;
    },
  });

  const pendingSceneCutsJobQuery = useQuery({
    queryKey: ["library-scene-cuts-job", pendingSceneCutsJobId, "slot"],
    queryFn: () => fetchSceneCutsJob(pendingSceneCutsJobId!),
    enabled:
      pendingSceneCutsJobId !== null &&
      pendingSceneCutsJobId !== activeSceneCutsJobId,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (
        status === "succeeded" ||
        status === "failed" ||
        query.state.error instanceof MissingJobError
      ) {
        return false;
      }
      return 800;
    },
  });

  const activeIngest = ingestJobQuery.data;
  const ingestMissing = ingestJobQuery.error instanceof MissingJobError;
  const ingestActive =
    ingestJobId !== null &&
    !ingestMissing &&
    (activeIngest === undefined ||
      activeIngest.status === "queued" ||
      activeIngest.status === "running");
  const result = activeIngest?.status === "succeeded" ? activeIngest.result : null;
  const libraryWritten = result?.library_written === true;

  const activePropose = proposeJobQuery.data;
  const proposeMissing = proposeJobQuery.error instanceof MissingJobError;
  const proposeActive =
    proposeJobId !== null &&
    !proposeMissing &&
    (activePropose === undefined ||
      activePropose.status === "queued" ||
      activePropose.status === "running");

  const activeSceneCuts = sceneCutsJobQuery.data;
  const sceneCutsMissing = sceneCutsJobQuery.error instanceof MissingJobError;
  const sceneCutsActive =
    activeSceneCutsJobId !== null &&
    !sceneCutsMissing &&
    (activeSceneCuts === undefined ||
      activeSceneCuts.status === "queued" ||
      activeSceneCuts.status === "running");

  const slotSceneCuts =
    pendingSceneCutsJobId === activeSceneCutsJobId
      ? activeSceneCuts
      : pendingSceneCutsJobQuery.data;
  const slotSceneCutsMissing =
    pendingSceneCutsJobId === activeSceneCutsJobId
      ? sceneCutsMissing
      : pendingSceneCutsJobQuery.error instanceof MissingJobError;
  const sceneCutsSlotBusy =
    pendingSceneCutsJobId !== null &&
    !slotSceneCutsMissing &&
    (slotSceneCuts === undefined ||
      slotSceneCuts.status === "queued" ||
      slotSceneCuts.status === "running");

  const workSlotBusy =
    ingestMutation.isPending ||
    proposeMutation.isPending ||
    ingestActive ||
    proposeActive ||
    sceneCutsSlotBusy ||
    sceneCutsActive ||
    sceneCutsStartInflight !== null ||
    sceneCutsBusyRetryId !== null;

  const applyCompletedSceneCuts = (
    jobId: string,
    result: NonNullable<LibrarySceneCutsJob["result"]>,
  ) => {
    const scenes = result.scenes.map((scene) => ({
      startFrame: scene.start_frame,
      endFrame: scene.end_frame,
    }));
    const first = scenes[0] ?? null;
    setSources((current) =>
      current.map((source) => {
        if (
          source.sceneCutsJobId !== jobId ||
          source.appliedSceneCutsJobId === jobId
        ) {
          return source;
        }
        return {
          ...source,
          appliedSceneCutsJobId: jobId,
          scenes,
          selectedSceneIndex: first ? 0 : null,
          sceneClick: null,
          frameIndex: first ? first.startFrame : source.frameIndex,
          timing:
            source.timing.status === "ready"
              ? {
                  status: "ready",
                  fps: result.fps,
                  frameCount: result.frame_count,
                }
              : source.timing,
        };
      }),
    );
  };

  if (result && ingestJobId !== null && ingestJobId !== clearedIngestJobId) {
    setClearedIngestJobId(ingestJobId);
    if (ingestKeptSource(result)) {
      const active = sources.find((source) => source.id === activeId) ?? sources[0];
      if (active) {
        const remaining = sources.filter((source) => source.id !== active.id);
        setSources(remaining);
        selectActiveSource(remaining[0]?.id ?? null);
      }
    }
  }

  if (
    activeSceneCuts?.status === "succeeded" &&
    activeSceneCuts.result &&
    activeSceneCutsJobId !== null
  ) {
    const needsApply = sources.some(
      (source) =>
        source.sceneCutsJobId === activeSceneCutsJobId &&
        source.appliedSceneCutsJobId !== activeSceneCutsJobId,
    );
    if (needsApply) {
      applyCompletedSceneCuts(activeSceneCutsJobId, activeSceneCuts.result);
    }
  }

  if (
    pendingSceneCutsJobId !== null &&
    pendingSceneCutsJobId !== activeSceneCutsJobId &&
    slotSceneCuts?.status === "succeeded" &&
    slotSceneCuts.result
  ) {
    const needsApply = sources.some(
      (source) =>
        source.sceneCutsJobId === pendingSceneCutsJobId &&
        source.appliedSceneCutsJobId !== pendingSceneCutsJobId,
    );
    if (needsApply) {
      applyCompletedSceneCuts(pendingSceneCutsJobId, slotSceneCuts.result);
    }
  }

  if (
    activePropose?.status === "succeeded" &&
    activePropose.result &&
    proposeJobId !== null &&
    proposeJobId !== appliedProposeJobId &&
    proposeSceneCapture !== null
  ) {
    setAppliedProposeJobId(proposeJobId);
    const proposed = activePropose.result.ranges;
    const pose = {
      sceneStart: activePropose.result.scene_start,
      keypoints: activePropose.result.keypoints_2d,
      scores: activePropose.result.scores,
    };
    const { sourceId, scene } = proposeSceneCapture;
    setEmptyFind(proposed.length === 0);
    setSources((current) =>
      current.map((source) => {
        if (source.id !== sourceId) {
          return source;
        }
        const ranges = mergeSceneProposeRanges(source.ranges, proposed, scene);
        const selected = ranges[0] ?? null;
        const firstInScene =
          ranges.find((range) => clipBelongsToScene(range.startFrame, scene)) ??
          null;
        return {
          ...source,
          ranges,
          selectedRangeId: firstInScene?.id ?? selected?.id ?? null,
          frameIndex: firstInScene
            ? firstInScene.startFrame
            : source.frameIndex,
          pose,
        };
      }),
    );
  }

  useEffect(() => {
    if (libraryWritten) {
      void queryClient.invalidateQueries({ queryKey: ["library"] });
    }
  }, [libraryWritten, queryClient]);

  useEffect(() => {
    const nextUrls = sources.map((source) => source.objectUrl);
    for (const url of objectUrlsRef.current) {
      if (!nextUrls.includes(url)) {
        URL.revokeObjectURL(url);
      }
    }
    objectUrlsRef.current = nextUrls;
  }, [sources]);

  useEffect(() => {
    return () => {
      for (const url of objectUrlsRef.current) {
        URL.revokeObjectURL(url);
      }
    };
  }, []);

  useEffect(() => {
    if (!activeSource) {
      return;
    }
    if (activeSource.timing.status !== "ready") {
      return;
    }
    if (activeSource.sceneCutsJobId !== null) {
      return;
    }
    if (sceneCutsStartError !== null) {
      return;
    }
    if (workSlotBusy) {
      return;
    }
    if (sceneCutsBusyRetryId !== null) {
      return;
    }

    const sourceId = activeSource.id;
    if (sceneCutsKickoffRef.current.has(sourceId)) {
      return;
    }
    sceneCutsKickoffRef.current.add(sourceId);
    setSceneCutsStartInflight(sourceId);
    const file = activeSource.file;

    void startSceneCuts(file)
      .then((jobId) => {
        sceneCutsKickoffRef.current.delete(sourceId);
        setSceneCutsStartInflight((current) =>
          current === sourceId ? null : current,
        );
        setSources((current) =>
          current.map((source) =>
            source.id === sourceId && source.sceneCutsJobId === null
              ? { ...source, sceneCutsJobId: jobId }
              : source,
          ),
        );
        if (activeIdRef.current === sourceId) {
          setSceneCutsStartError(null);
        }
      })
      .catch((error: unknown) => {
        const message =
          error instanceof Error ? error.message : "Camera-cut scan failed";
        if (message === BUSY_CONFLICT) {
          setSceneCutsStartInflight((current) =>
            current === sourceId ? null : current,
          );
          if (activeIdRef.current !== sourceId) {
            sceneCutsKickoffRef.current.delete(sourceId);
            return;
          }
          sceneCutsBusyRetryIdRef.current = sourceId;
          setSceneCutsBusyRetryId(sourceId);
          if (sceneCutsBusyRetryRef.current !== null) {
            clearTimeout(sceneCutsBusyRetryRef.current);
          }
          sceneCutsBusyRetryRef.current = setTimeout(() => {
            sceneCutsBusyRetryRef.current = null;
            sceneCutsBusyRetryIdRef.current = null;
            sceneCutsKickoffRef.current.delete(sourceId);
            setSceneCutsBusyRetryId((current) =>
              current === sourceId ? null : current,
            );
            setSceneCutsRetryTick((tick) => tick + 1);
          }, SCENE_CUTS_BUSY_RETRY_MS);
          return;
        }
        sceneCutsKickoffRef.current.delete(sourceId);
        setSceneCutsStartInflight((current) =>
          current === sourceId ? null : current,
        );
        if (activeIdRef.current !== sourceId) {
          return;
        }
        setSceneCutsStartError(message);
      });
  }, [
    activeSource,
    workSlotBusy,
    sceneCutsStartError,
    sceneCutsRetryTick,
    sceneCutsBusyRetryId,
  ]);

  const selectedRange =
    activeSource?.ranges.find((range) => range.id === activeSource.selectedRangeId) ??
    null;
  const busy = workSlotBusy;
  const errorMessage =
    formError ??
    ingestMutation.error?.message ??
    proposeMutation.error?.message ??
    sceneCutsStartError ??
    null;
  const derivedPlayerId = resolvePlayerId(
    player.player_name,
    libraryQuery.data?.players ?? [],
  );
  const timingReady = activeSource?.timing.status === "ready";
  const displayedClick = selectedRange
    ? selectedRange.click
    : (activeSource?.sceneClick ?? null);
  const findShotsIsCurrentStep =
    Boolean(activeSource) &&
    activeSource?.selectedSceneIndex !== null &&
    Boolean(activeSource?.sceneClick) &&
    (activeSource?.ranges.length ?? 0) === 0;

  const updateSource = (id: number, patch: Partial<HighlightSource>) => {
    setSources((current) =>
      current.map((source) => (source.id === id ? { ...source, ...patch } : source)),
    );
  };

  const loadTiming = (sourceId: number, file: File) => {
    fetchClipTiming(file)
      .then((timing) => {
        setSources((current) =>
          current.map((source) =>
            source.id === sourceId
              ? {
                  ...source,
                  timing: {
                    status: "ready",
                    fps: timing.fps,
                    frameCount: timing.frameCount,
                  },
                }
              : source,
          ),
        );
        setSceneCutsStartError(null);
      })
      .catch((error: unknown) => {
        const message = error instanceof Error ? error.message : "Preview failed";
        setSources((current) =>
          current.map((source) =>
            source.id === sourceId
              ? { ...source, timing: { status: "error", message } }
              : source,
          ),
        );
      });
  };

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
      id: nextSourceId.current++,
      file,
      objectUrl: URL.createObjectURL(file),
      timing: { status: "loading" } as TimingState,
      sceneCutsJobId: null,
      appliedSceneCutsJobId: null,
      scenes: [],
      selectedSceneIndex: null,
      sceneClick: null,
      ranges: [],
      selectedRangeId: null,
      frameIndex: 0,
      pose: null,
    }));
    setSources((current) => [...current, ...added]);
    selectActiveSource(added[0].id);
    setEmptyFind(false);
    for (const source of added) {
      loadTiming(source.id, source.file);
    }
  };

  const removeActiveSource = () => {
    if (!activeSource) {
      return;
    }
    const remaining = sources.filter((source) => source.id !== activeSource.id);
    setSources(remaining);
    selectActiveSource(remaining[0]?.id ?? null);
    setEmptyFind(false);
  };

  const selectRange = (rangeId: number) => {
    if (!activeSource) {
      return;
    }
    const range = activeSource.ranges.find((item) => item.id === rangeId);
    if (!range) {
      return;
    }
    const inside =
      activeSource.frameIndex >= range.startFrame &&
      activeSource.frameIndex <= range.endFrame;
    updateSource(activeSource.id, {
      selectedRangeId: rangeId,
      frameIndex: inside ? activeSource.frameIndex : range.startFrame,
    });
  };

  const selectScene = (sceneIndex: number) => {
    if (!activeSource) {
      return;
    }
    const scene = activeSource.scenes[sceneIndex];
    if (!scene) {
      return;
    }
    updateSource(activeSource.id, {
      selectedSceneIndex: sceneIndex,
      sceneClick: null,
      frameIndex: scene.startFrame,
      selectedRangeId: null,
    });
    setEmptyFind(false);
  };

  const handleVideoClick = (point: NaturalPoint, frame: number) => {
    if (!activeSource) {
      return;
    }
    const click = { ...point, frame };
    if (activeSource.selectedRangeId !== null) {
      const selected = activeSource.ranges.find(
        (range) => range.id === activeSource.selectedRangeId,
      );
      if (!selected || !frameInRange(frame, selected)) {
        setFormError("Click the shooter on a frame inside the selected clip.");
        updateSource(activeSource.id, { frameIndex: frame });
        return;
      }
      setFormError(null);
      updateSource(activeSource.id, {
        frameIndex: frame,
        ranges: activeSource.ranges.map((range) =>
          range.id === activeSource.selectedRangeId ? { ...range, click } : range,
        ),
      });
      return;
    }
    const sceneIndex = activeSource.selectedSceneIndex;
    const scene =
      sceneIndex !== null ? (activeSource.scenes[sceneIndex] ?? null) : null;
    if (!scene) {
      updateSource(activeSource.id, { frameIndex: frame });
      return;
    }
    if (!frameInRange(frame, scene)) {
      setFormError("Click the shooter on a frame inside the selected scene.");
      updateSource(activeSource.id, { frameIndex: frame });
      return;
    }
    setFormError(null);
    updateSource(activeSource.id, { sceneClick: click, frameIndex: frame });
  };

  const findShots = () => {
    if (!activeSource || busy) {
      return;
    }
    setFormError(null);
    proposeMutation.reset();
    if (activeSource.timing.status !== "ready") {
      setFormError("Wait for clip timing before finding shots.");
      return;
    }
    if (activeSource.selectedSceneIndex === null) {
      setFormError("Open a scene before finding shots.");
      return;
    }
    const scene = activeSource.scenes[activeSource.selectedSceneIndex];
    if (!scene) {
      setFormError("Open a scene before finding shots.");
      return;
    }
    if (!activeSource.sceneClick) {
      setFormError("Click the shooter in the selected scene before finding shots.");
      return;
    }
    setProposeJobId(null);
    setEmptyFind(false);
    updateSource(activeSource.id, { pose: null });
    setProposeSceneCapture({
      sourceId: activeSource.id,
      scene: {
        startFrame: scene.startFrame,
        endFrame: scene.endFrame,
      },
    });
    const selected = activeSource.ranges.find(
      (range) => range.id === activeSource.selectedRangeId,
    );
    proposeMutation.mutate({
      file: activeSource.file,
      sourceType,
      shootingSide,
      click: activeSource.sceneClick,
      sceneStart: scene.startFrame,
      sceneEnd: scene.endFrame,
      jerseyNumber: selected?.jerseyNumber ?? "",
      teamColor: selected?.teamColor ?? "",
    });
  };

  const addClip = () => {
    if (!activeSource || activeSource.timing.status !== "ready") {
      return;
    }
    const next = defaultAddedRange(
      activeSource.frameIndex,
      activeSource.timing.frameCount,
      activeSource.timing.fps,
    );
    const nextId =
      activeSource.ranges.reduce((maxId, range) => Math.max(maxId, range.id), 0) + 1;
    const range: EditableClipRange = {
      id: nextId,
      ...next,
      click: null,
      jerseyNumber: "",
      teamColor: "",
    };
    updateSource(activeSource.id, {
      ranges: addClipRange(activeSource.ranges, range),
      selectedRangeId: range.id,
    });
    setEmptyFind(false);
  };

  const deleteSelected = () => {
    if (!activeSource || activeSource.selectedRangeId === null) {
      return;
    }
    const remaining = deleteClipRange(activeSource.ranges, activeSource.selectedRangeId);
    updateSource(activeSource.id, {
      ranges: remaining,
      selectedRangeId: remaining[0]?.id ?? null,
    });
  };

  const submit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (busy || !activeSource) {
      return;
    }
    ingestMutation.reset();
    const missing = missingPlayerField(player);
    if (missing) {
      setFormError(missing);
      return;
    }
    if (activeSource.timing.status !== "ready") {
      setFormError("Clip timing is required before ingest.");
      return;
    }
    if (activeSource.ranges.length === 0) {
      setFormError("Find shots or add a clip before ingest.");
      return;
    }
    if (rangesMissingClick(activeSource.ranges)) {
      setFormError("Click the shooter on every clip before ingest.");
      return;
    }
    if (rangesClickOutside(activeSource.ranges)) {
      setFormError("Click the shooter on a frame inside every clip before ingest.");
      return;
    }
    setFormError(null);
    setIngestJobId(null);
    ingestMutation.mutate({
      player,
      sourceType,
      shootingSide,
      source: activeSource,
    });
  };

  return (
    <div className="mb-8 space-y-6 border-b border-line pb-8">
      <section aria-labelledby="add-clips-heading" className="space-y-6">
        <div>
          <h2 id="add-clips-heading" className="text-lg font-normal text-ink">
            Add clips
          </h2>
          <p className="mt-1 text-sm text-muted">
            Upload a highlight, find camera cuts, open a scene, click the shooter,
            then find shots in that scene. Adjust ranges and ingest when every clip
            has a shooter click. Submit a separate batch for each player.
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
                <Input
                  id={`ingest-${field.name}`}
                  name={field.name}
                  type="text"
                  required={field.required}
                  value={player[field.name]}
                  onChange={(event) => {
                    const { value } = event.target;
                    setPlayer((current) => ({ ...current, [field.name]: value }));
                  }}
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
              "relative overflow-hidden rounded-xl border border-dashed border-line bg-canvas px-6 py-10 text-center focus-within:ring-2 focus-within:ring-accent",
              busy && "opacity-50",
            )}
          >
            {activeSource ? null : <ParticleField />}
            <label
              className={cn(
                "relative z-10 flex flex-col items-center gap-2",
                busy ? "cursor-not-allowed" : "cursor-pointer",
              )}
            >
              <span className="text-base font-medium text-ink">
                Drop highlights or browse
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

          {activeSource ? (
            <fieldset disabled={busy} className="min-w-0 space-y-4 disabled:opacity-50">
              <div className="flex flex-wrap items-center justify-between gap-3">
                {sources.length > 1 ? (
                  <div role="group" aria-label="Selected highlights" className="flex flex-wrap gap-2">
                    {sources.map((source) => (
                      <button
                        key={source.id}
                        type="button"
                        aria-pressed={source.id === activeSource.id}
                        onClick={() => {
                          selectActiveSource(source.id);
                          setEmptyFind(false);
                        }}
                        className={cn(
                          "min-h-10 rounded-lg border px-3 text-sm font-medium outline-none focus-visible:ring-2 focus-visible:ring-accent",
                          source.id === activeSource.id
                            ? "border-ink bg-transparent text-ink"
                            : "border-line bg-transparent text-muted hover:text-ink",
                        )}
                      >
                        {source.file.name}
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-muted" role="status">
                    Selected: {activeSource.file.name}
                  </p>
                )}
                <Button variant="ghost" onClick={removeActiveSource}>
                  Remove clip
                </Button>
              </div>

              {activeSource.timing.status === "loading" ? (
                <p className="text-sm text-muted" role="status">
                  Reading clip timing…
                </p>
              ) : null}
              {activeSource.timing.status === "error" ? (
                <StatusBanner tone="warning">
                  {activeSource.timing.message} Find shots and ingest stay blocked
                  until this highlight can be decoded.
                </StatusBanner>
              ) : null}

              {timingReady && activeSource.timing.status === "ready" ? (
                <div className="grid gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(16rem,1fr)]">
                  <div className="space-y-4">
                    <div
                      className={
                        activeSource.pose
                          ? "grid gap-4 sm:grid-cols-[minmax(0,1.4fr)_minmax(12rem,0.8fr)]"
                          : undefined
                      }
                    >
                      <ClipVideoStage
                        key={activeSource.id}
                        src={activeSource.objectUrl}
                        fps={activeSource.timing.fps}
                        frameCount={activeSource.timing.frameCount}
                        frameIndex={activeSource.frameIndex}
                        click={displayedClick}
                        disabled={busy}
                        onFrameIndexChange={(frameIndex) => {
                          updateSource(activeSource.id, { frameIndex });
                        }}
                        onClickPoint={handleVideoClick}
                      />
                      {activeSource.pose ? (
                        <ShooterSkeletonBox
                          pose={activeSource.pose}
                          frameIndex={activeSource.frameIndex}
                        />
                      ) : null}
                    </div>
                    <ClipTimeline
                      frameCount={activeSource.timing.frameCount}
                      scenes={activeSource.scenes}
                      selectedSceneIndex={activeSource.selectedSceneIndex}
                      ranges={activeSource.ranges}
                      selectedRangeId={activeSource.selectedRangeId}
                      disabled={busy}
                      onSelectScene={selectScene}
                      onSelectRange={selectRange}
                      onRangeChange={(id, next) => {
                        setSources((current) =>
                          current.map((source) => {
                            if (
                              source.id !== activeSource.id ||
                              source.timing.status !== "ready"
                            ) {
                              return source;
                            }
                            const clamped = clampRange(
                              next.startFrame,
                              next.endFrame,
                              source.timing.frameCount,
                            );
                            return {
                              ...source,
                              ranges: source.ranges.map((range) =>
                                range.id === id
                                  ? clearClickOutsideRange({ ...range, ...clamped })
                                  : range,
                              ),
                            };
                          }),
                        );
                      }}
                    />
                    <p className="text-sm text-muted">
                      {selectedRange
                        ? selectedRange.click
                          ? "Clip lock saved. Adjust the range or ingest."
                          : "Click the shooter on a frame inside the selected clip."
                        : activeSource.selectedSceneIndex === null
                          ? "Wait for camera cuts, then open a scene."
                          : activeSource.sceneClick
                            ? "Shooter click saved for this scene. Find shots or add a clip."
                            : "Click the shooter inside the selected scene, then find shots."}
                    </p>
                    <Button
                      variant={findShotsIsCurrentStep ? "primary" : "secondary"}
                      className="w-full sm:w-auto"
                      disabled={
                        busy ||
                        activeSource.selectedSceneIndex === null ||
                        !activeSource.sceneClick
                      }
                      onClick={findShots}
                    >
                      {proposeMutation.isPending || proposeActive
                        ? "Finding shots…"
                        : "Find shots"}
                    </Button>
                  </div>
                  <div className="space-y-4">
                    {activeSource.scenes.length > 0 ? (
                      <section aria-labelledby="scenes-heading" className="space-y-2">
                        <h3
                          id="scenes-heading"
                          className="text-sm font-medium text-ink"
                        >
                          Camera-cut scenes
                        </h3>
                        <ul className="divide-y divide-line rounded-lg border border-line">
                          {activeSource.scenes.map((scene, index) => {
                            const selected =
                              index === activeSource.selectedSceneIndex;
                            return (
                              <li key={`${scene.startFrame}-${scene.endFrame}`}>
                                <button
                                  type="button"
                                  disabled={busy}
                                  aria-pressed={selected}
                                  onClick={() => {
                                    selectScene(index);
                                  }}
                                  className={cn(
                                    "flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-sm outline-none focus-visible:ring-2 focus-visible:ring-accent",
                                    selected
                                      ? "bg-accent/10 font-medium text-ink"
                                      : "text-ink hover:bg-canvas",
                                  )}
                                >
                                  <span>Scene {index + 1}</span>
                                  <span className="font-mono text-xs text-muted">
                                    {scene.startFrame}–{scene.endFrame}
                                  </span>
                                </button>
                              </li>
                            );
                          })}
                        </ul>
                      </section>
                    ) : null}
                    {emptyFind ? (
                      <StatusBanner tone="warning">
                        No shot attempts were found. Add a clip to mark a range by
                        hand.
                      </StatusBanner>
                    ) : null}
                    <ClipRangeList
                      ranges={activeSource.ranges}
                      selectedRangeId={activeSource.selectedRangeId}
                      disabled={busy}
                      onSelectRange={selectRange}
                      onAddClip={addClip}
                      onDeleteSelected={deleteSelected}
                    />
                    {selectedRange ? (
                      <div className="grid gap-4">
                        <Field id="ingest-jersey" label="Jersey number (optional)">
                          <Input
                            id="ingest-jersey"
                            type="number"
                            min={0}
                            max={99}
                            inputMode="numeric"
                            placeholder="0–99"
                            value={selectedRange.jerseyNumber}
                            onChange={(event) => {
                              updateSource(activeSource.id, {
                                ranges: activeSource.ranges.map((range) =>
                                  range.id === selectedRange.id
                                    ? { ...range, jerseyNumber: event.target.value }
                                    : range,
                                ),
                              });
                            }}
                          />
                        </Field>
                        <Field id="ingest-team-color" label="Team color (optional)">
                          <Input
                            id="ingest-team-color"
                            type="text"
                            placeholder="home, away, or #RRGGBB"
                            value={selectedRange.teamColor}
                            onChange={(event) => {
                              updateSource(activeSource.id, {
                                ranges: activeSource.ranges.map((range) =>
                                  range.id === selectedRange.id
                                    ? { ...range, teamColor: event.target.value }
                                    : range,
                                ),
                              });
                            }}
                          />
                        </Field>
                      </div>
                    ) : null}
                  </div>
                </div>
              ) : null}
            </fieldset>
          ) : null}

          <StatusBanner tone="warning">
            A successful ingest rebuilds the library from accepted ingest records
            only.
          </StatusBanner>

          {errorMessage ? <StatusBanner tone="danger">{errorMessage}</StatusBanner> : null}

          <Button
            type="submit"
            variant={findShotsIsCurrentStep ? "secondary" : "primary"}
            disabled={!activeSource || busy}
            className="w-full sm:w-auto"
          >
            {ingestMutation.isPending
              ? "Uploading clips…"
              : ingestActive
                ? "Ingesting…"
                : "Ingest clips"}
          </Button>
        </form>

        {sceneCutsActive ? (
          <StatusBanner tone="info">
            {activeSceneCuts?.status === "running"
              ? `Finding camera cuts — ${activeSceneCuts.stage}`
              : "Camera-cut scan queued…"}
          </StatusBanner>
        ) : null}
        {sceneCutsActive && sceneCutsJobQuery.isError ? (
          <StatusBanner tone="warning">
            {sceneCutsJobQuery.error.message}. Retrying…
          </StatusBanner>
        ) : null}
        {sceneCutsMissing ? (
          <StatusBanner tone="danger">{sceneCutsJobQuery.error?.message}</StatusBanner>
        ) : null}
        {activeSceneCuts?.status === "failed" ? (
          <StatusBanner tone="danger">
            Camera-cut scan failed: {activeSceneCuts.error ?? "unknown error"}
          </StatusBanner>
        ) : null}
        {timingReady &&
        activeSource &&
        activeSource.timing.status === "ready" &&
        !sceneCutsActive &&
        activeSource.scenes.length === 0 &&
        activeSource.sceneCutsJobId === null &&
        sceneCutsStartError === null &&
        (workSlotBusy ||
          sceneCutsStartInflight === activeSource.id ||
          sceneCutsBusyRetryId === activeSource.id) ? (
          <StatusBanner tone="info">
            {sceneCutsStartInflight === activeSource.id
              ? "Starting camera-cut scan…"
              : sceneCutsBusyRetryId === activeSource.id
                ? "Waiting to retry camera-cut scan…"
                : "Waiting for the current job to finish…"}
          </StatusBanner>
        ) : null}
        {timingReady &&
        activeSource &&
        activeSource.timing.status === "ready" &&
        !sceneCutsActive &&
        activeSource.scenes.length === 0 &&
        activeSource.sceneCutsJobId === null &&
        sceneCutsStartError === null &&
        !workSlotBusy &&
        sceneCutsStartInflight !== activeSource.id &&
        sceneCutsBusyRetryId !== activeSource.id ? (
          <StatusBanner tone="danger">
            Camera-cut scan did not start. Re-add the highlight or try again later.
          </StatusBanner>
        ) : null}

        {proposeActive ? (
          <StatusBanner tone="info">
            {activePropose?.status === "running"
              ? `Finding shots — ${activePropose.stage}`
              : "Find shots queued…"}
          </StatusBanner>
        ) : null}
        {proposeActive && proposeJobQuery.isError ? (
          <StatusBanner tone="warning">{proposeJobQuery.error.message}. Retrying…</StatusBanner>
        ) : null}
        {proposeMissing ? (
          <StatusBanner tone="danger">{proposeJobQuery.error?.message}</StatusBanner>
        ) : null}
        {activePropose?.status === "failed" ? (
          <StatusBanner tone="danger">
            Find shots failed: {activePropose.error ?? "unknown error"}
          </StatusBanner>
        ) : null}

        {ingestActive ? (
          <StatusBanner tone="info">
            {activeIngest?.status === "running"
              ? `Ingest running — ${activeIngest.stage}`
              : "Ingest queued…"}
          </StatusBanner>
        ) : null}
        {ingestActive && ingestJobQuery.isError ? (
          <StatusBanner tone="warning">{ingestJobQuery.error.message}. Retrying…</StatusBanner>
        ) : null}
        {ingestMissing ? (
          <StatusBanner tone="danger">{ingestJobQuery.error?.message}</StatusBanner>
        ) : null}
        {activeIngest?.status === "failed" ? (
          <StatusBanner tone="danger">
            Ingest failed: {activeIngest.error ?? "unknown error"}
          </StatusBanner>
        ) : null}
        {result ? <IngestOutcomes result={result} /> : null}
      </section>
    </div>
  );
}
