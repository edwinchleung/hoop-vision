import { z } from "zod";

const poseFrameSchema = z.array(z.array(z.tuple([z.number(), z.number()])));
const scoreFrameSchema = z.array(z.array(z.number()));

export const StatusSchema = z.object({
  fixture: z.boolean(),
  device: z.string(),
  data_root: z.string(),
  model_root: z.string(),
  pipeline_version: z.string(),
  schema_version: z.number(),
  models: z.object({
    players: z.boolean(),
    ball: z.boolean(),
    pose: z.boolean(),
  }),
  library: z.boolean(),
});

export type StatusPayload = z.infer<typeof StatusSchema>;

export const CatalogRowSchema = z.object({
  shot_id: z.string().min(1),
  run_id: z.string().min(1),
  schema_version: z.number(),
  pipeline_version: z.string(),
  source_type: z.string(),
  player_name: z.string().nullable(),
  fps: z.number(),
  frame_count: z.number(),
  quality_flags: z.array(z.string()),
  labels: z.record(z.string(), z.string()),
  created_at: z.string(),
});

export type CatalogRow = z.infer<typeof CatalogRowSchema>;

export const CatalogListSchema = z.object({
  shots: z.array(CatalogRowSchema),
});

const featureMapSchema = z.record(
  z.string(),
  z.union([z.number(), z.string(), z.boolean(), z.array(z.number())]),
);

export const ShotDetailSchema = CatalogRowSchema.extend({
  git_sha: z.string(),
  git_dirty: z.boolean(),
  camera_notes: z.string().nullable(),
  model_ids: z.record(z.string(), z.string()),
  model_hashes: z.record(z.string(), z.string()),
  phases: z.record(z.string(), z.number()),
  base_features: featureMapSchema,
  upper_features: featureMapSchema,
  match: z.record(z.string(), z.unknown()),
});

export type ShotDetail = z.infer<typeof ShotDetailSchema>;

export const PosePayloadSchema = z.object({
  shot_id: z.string().min(1),
  run_id: z.string().min(1),
  fps: z.number(),
  keypoints_2d: poseFrameSchema,
  scores: scoreFrameSchema,
  timestamps: z.array(z.number()),
});

export type PosePayload = z.infer<typeof PosePayloadSchema>;

export const LibraryPlayerSummarySchema = z.object({
  player_id: z.string().min(1),
  player_name: z.string(),
});

export const LibraryListSchema = z.object({
  players: z.array(LibraryPlayerSummarySchema),
  missing: z.boolean(),
});

export type LibraryList = z.infer<typeof LibraryListSchema>;

export const LibraryPlayerDetailSchema = z.object({
  player_id: z.string().min(1),
  player_name: z.string(),
  base_features: featureMapSchema,
  upper_features: featureMapSchema,
  latest_shot_id: z.string().nullable(),
  latest_run_id: z.string().nullable(),
});

export type LibraryPlayerDetail = z.infer<typeof LibraryPlayerDetailSchema>;

export const JobStageSchema = z.enum([
  "upload",
  "lock",
  "pose",
  "match",
  "done",
]);

export type JobStage = z.infer<typeof JobStageSchema>;

export const JobStatusSchema = z.enum([
  "queued",
  "running",
  "succeeded",
  "failed",
]);

export type JobStatus = z.infer<typeof JobStatusSchema>;

export const CoachingDeltasSchema = z.object({
  hip_drop: z.number(),
  stance_width: z.number(),
  knee_flexion_mean: z.number(),
  elbow_flare: z.number(),
  set_point_height: z.number(),
  release_angle: z.number(),
  wrist_path_mean: z.number(),
  coaching: z.array(z.string()),
});

export type CoachingDeltas = z.infer<typeof CoachingDeltasSchema>;

export const MatchResultSchema = z.object({
  base_player_id: z.string(),
  upper_player_id: z.string(),
  base_distance: z.number(),
  upper_distance: z.number(),
  deltas: CoachingDeltasSchema,
});

export type MatchResult = z.infer<typeof MatchResultSchema>;

/** Match ids and distances as stored on disk in shot.json (no coaching deltas). */
export const StoredMatchSchema = z.object({
  base_player_id: z.string(),
  upper_player_id: z.string(),
  base_distance: z.number(),
  upper_distance: z.number(),
});

export type StoredMatch = z.infer<typeof StoredMatchSchema>;

export const UploadResultSchema = z.object({
  shot_id: z.string(),
  run_id: z.string(),
  match: MatchResultSchema,
  quality_flags: z.array(z.string()),
  labels: z.record(z.string(), z.string()),
  warning: z.string().nullable(),
  match_pose_placeholder: z.boolean(),
  match_pose_player_id: z.string().nullable(),
  phases: z.record(z.string(), z.number()),
  fps: z.number(),
  keypoints_2d: poseFrameSchema,
  scores: scoreFrameSchema,
  timestamps: z.array(z.number()),
  match_keypoints_2d: poseFrameSchema.nullable(),
  match_scores: scoreFrameSchema.nullable(),
});

export type UploadResult = z.infer<typeof UploadResultSchema>;

export const UploadJobSchema = z.object({
  job_id: z.string(),
  status: JobStatusSchema,
  stage: JobStageSchema,
  error: z.string().nullable(),
  result: UploadResultSchema.nullable(),
});

export type UploadJob = z.infer<typeof UploadJobSchema>;

const libraryIngestStatusSchema = z.enum(["accepted", "rejected", "skipped", "failed"]);

const libraryIngestClipSchema = z.object({
  player_id: z.string(),
  clip_stem: z.string(),
  status: libraryIngestStatusSchema,
  shot_id: z.string().nullable(),
  run_id: z.string().nullable(),
  reason: z.string().nullable(),
});

export const LibraryIngestResultSchema = z.object({
  accepted: z.number(),
  rejected: z.number(),
  skipped: z.number(),
  failed: z.number(),
  clips: z.array(libraryIngestClipSchema),
  uploaded_statuses: z.array(libraryIngestStatusSchema),
  players: z.array(LibraryPlayerSummarySchema),
  library_written: z.boolean(),
});

export type LibraryIngestResult = z.infer<typeof LibraryIngestResultSchema>;

export const LibraryIngestJobSchema = z.object({
  job_id: z.string(),
  status: JobStatusSchema,
  stage: z.enum(["upload", "ingest", "done"]),
  error: z.string().nullable(),
  result: LibraryIngestResultSchema.nullable(),
});

export type LibraryIngestJob = z.infer<typeof LibraryIngestJobSchema>;

const libraryProposeRangeSchema = z.object({
  start_frame: z.number().int().nonnegative(),
  end_frame: z.number().int().nonnegative(),
});

export const LibraryProposeResultSchema = z.object({
  frame_count: z.number().int().positive(),
  fps: z.number().positive(),
  ranges: z.array(libraryProposeRangeSchema),
  scene_start: z.number().int().nonnegative(),
  keypoints_2d: poseFrameSchema,
  scores: scoreFrameSchema,
});

export type LibraryProposeResult = z.infer<typeof LibraryProposeResultSchema>;

export const LibraryProposeJobSchema = z.object({
  job_id: z.string(),
  status: JobStatusSchema,
  stage: z.enum(["upload", "propose", "done"]),
  error: z.string().nullable(),
  result: LibraryProposeResultSchema.nullable(),
});

export type LibraryProposeJob = z.infer<typeof LibraryProposeJobSchema>;

const librarySceneSpanSchema = z.object({
  start_frame: z.number().int().nonnegative(),
  end_frame: z.number().int().nonnegative(),
});

export const LibrarySceneCutsResultSchema = z.object({
  frame_count: z.number().int().positive(),
  fps: z.number().positive(),
  scenes: z.array(librarySceneSpanSchema),
});

export type LibrarySceneCutsResult = z.infer<typeof LibrarySceneCutsResultSchema>;

export const LibrarySceneCutsJobSchema = z.object({
  job_id: z.string(),
  status: JobStatusSchema,
  stage: z.enum(["upload", "cuts", "done"]),
  error: z.string().nullable(),
  result: LibrarySceneCutsResultSchema.nullable(),
});

export type LibrarySceneCutsJob = z.infer<typeof LibrarySceneCutsJobSchema>;

export const DELTA_FIELDS = [
  { key: "hip_drop", label: "Hip drop" },
  { key: "stance_width", label: "Stance width" },
  { key: "knee_flexion_mean", label: "Knee flexion (mean)" },
  { key: "elbow_flare", label: "Elbow flare" },
  { key: "set_point_height", label: "Set point height" },
  { key: "release_angle", label: "Release angle" },
  { key: "wrist_path_mean", label: "Wrist path (mean)" },
] as const satisfies ReadonlyArray<{
  key: keyof Omit<CoachingDeltas, "coaching">;
  label: string;
}>;

export const LOCK_CLICK_ERROR_HINTS = [
  "click is required",
  "auto lock is unsure",
  "click missed",
  "click or jersey number is required",
  "jersey number did not match",
  "provide a new click or number",
] as const;

export function jobNeedsLockClick(error: string | null | undefined): boolean {
  if (!error) {
    return false;
  }
  const lowered = error.toLowerCase();
  return LOCK_CLICK_ERROR_HINTS.some((hint) => lowered.includes(hint));
}

/** Fixture-shaped upload result for tests and client validation. */
export const FIXTURE_UPLOAD_RESULT: UploadResult = {
  shot_id: "clip",
  run_id: "run-fixture",
  match: {
    base_player_id: "curry",
    upper_player_id: "booker",
    base_distance: 0.12,
    upper_distance: 0.18,
    deltas: {
      hip_drop: 0.01,
      stance_width: 0.01,
      knee_flexion_mean: 1,
      elbow_flare: 0.01,
      set_point_height: -0.02,
      release_angle: 1,
      wrist_path_mean: 0.01,
      coaching: ["knee bend is shallower than curry"],
    },
  },
  quality_flags: ["cropped_body"],
  labels: { camera_view: "sideline" },
  warning: "This clip may be unscorable.",
  match_pose_placeholder: false,
  match_pose_player_id: "booker",
  phases: { dip: 1, set: 3, release: 5 },
  fps: 30,
  keypoints_2d: Array.from({ length: 8 }, () =>
    Array.from({ length: 17 }, (_, joint) => [joint * 4, joint * 3] as [number, number]),
  ),
  match_keypoints_2d: Array.from({ length: 8 }, (_, frame) =>
    Array.from({ length: 17 }, (_, joint) => [
      56 + joint * 2 - frame,
      88 + joint - frame * 2,
    ] as [number, number]),
  ),
  scores: Array.from({ length: 8 }, () => Array.from({ length: 17 }, () => 0.95)),
  match_scores: Array.from({ length: 8 }, () => Array.from({ length: 17 }, () => 0.95)),
  timestamps: Array.from({ length: 8 }, (_, index) => index / 30),
};