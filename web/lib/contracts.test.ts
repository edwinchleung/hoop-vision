import { describe, expect, it } from "vitest";

import {
  CatalogListSchema,
  CatalogRowSchema,
  FIXTURE_UPLOAD_RESULT,
  LibraryIngestJobSchema,
  LibraryIngestResultSchema,
  LibraryListSchema,
  LibraryProposeJobSchema,
  LibraryProposeResultSchema,
  LibrarySceneCutsJobSchema,
  LibrarySceneCutsResultSchema,
  LibraryPlayerDetailSchema,
  PosePayloadSchema,
  ShotDetailSchema,
  StatusSchema,
  StoredMatchSchema,
  UploadResultSchema,
} from "@/lib/contracts";
import { matchArraysDifferFromUser } from "@/lib/match-playback";

describe("StatusSchema", () => {
  it("rejects malformed status payloads", () => {
    const result = StatusSchema.safeParse({
      fixture: "yes",
      device: 1,
    });
    expect(result.success).toBe(false);
  });

  it("accepts a valid status payload", () => {
    const result = StatusSchema.safeParse({
      fixture: true,
      device: "cpu",
      data_root: "data",
      model_root: "/models",
      pipeline_version: "0.2.0",
      schema_version: 1,
      models: { players: false, ball: false, pose: false },
      library: false,
    });
    expect(result.success).toBe(true);
  });
});

const FIXTURE_CATALOG_ROW = {
  shot_id: "clip",
  run_id: "run-fixture",
  schema_version: 1,
  pipeline_version: "0.2.0",
  source_type: "phone",
  player_name: null,
  fps: 30,
  frame_count: 8,
  quality_flags: ["cropped_body"],
  labels: { camera_view: "sideline" },
  created_at: "2026-01-01T00:00:00Z",
};

describe("catalog and library schemas", () => {
  it("accepts fixture-like catalog, shot, pose, and library payloads", () => {
    expect(CatalogRowSchema.safeParse(FIXTURE_CATALOG_ROW).success).toBe(true);
    expect(
      CatalogListSchema.safeParse({ shots: [FIXTURE_CATALOG_ROW] }).success,
    ).toBe(true);
    expect(
      ShotDetailSchema.safeParse({
        ...FIXTURE_CATALOG_ROW,
        git_sha: "abc123",
        git_dirty: false,
        camera_notes: null,
        model_ids: { pose: "rtmw" },
        model_hashes: { pose: "hash" },
        phases: { dip: 1, set: 3, release: 5 },
        base_features: { hip_drop: 0.1 },
        upper_features: { release_angle: 44 },
        match: FIXTURE_UPLOAD_RESULT.match,
      }).success,
    ).toBe(true);
    expect(
      PosePayloadSchema.safeParse({
        shot_id: "clip",
        run_id: "run-fixture",
        fps: 30,
        keypoints_2d: FIXTURE_UPLOAD_RESULT.keypoints_2d,
        scores: FIXTURE_UPLOAD_RESULT.scores,
        timestamps: FIXTURE_UPLOAD_RESULT.timestamps,
      }).success,
    ).toBe(true);
    expect(
      LibraryListSchema.safeParse({
        players: [{ player_id: "curry", player_name: "Stephen Curry" }],
        missing: false,
      }).success,
    ).toBe(true);
    expect(
      LibraryPlayerDetailSchema.safeParse({
        player_id: "curry",
        player_name: "Stephen Curry",
        base_features: { hip_drop: 0.1 },
        upper_features: { release_angle: 45 },
        latest_shot_id: "clip",
        latest_run_id: "run-fixture",
      }).success,
    ).toBe(true);
  });

  it("rejects catalog rows missing ids", () => {
    expect(
      CatalogRowSchema.safeParse({ ...FIXTURE_CATALOG_ROW, shot_id: "" })
        .success,
    ).toBe(false);
    expect(
      LibraryPlayerDetailSchema.safeParse({
        player_id: "",
        player_name: "x",
        base_features: {},
        upper_features: {},
        latest_shot_id: null,
        latest_run_id: null,
      }).success,
    ).toBe(false);
  });
});

const FIXTURE_INGEST_JOB = {
  job_id: "ingest-fixture",
  status: "succeeded",
  stage: "done",
  error: null,
  result: {
    accepted: 1,
    rejected: 0,
    skipped: 0,
    failed: 1,
    clips: [
      {
        player_id: "tatum",
        clip_stem: "shot1",
        status: "accepted",
        shot_id: "tatum-shot1",
        run_id: "run-fixture",
        reason: null,
      },
      {
        player_id: "tatum",
        clip_stem: "shot2",
        status: "failed",
        shot_id: null,
        run_id: null,
        reason: "no shooter",
      },
    ],
    uploaded_statuses: ["accepted", "failed"],
    players: [{ player_id: "tatum", player_name: "Jayson Tatum" }],
    library_written: true,
  },
};

describe("LibraryIngestJobSchema", () => {
  it("accepts a fixture-like succeeded ingest job", () => {
    expect(LibraryIngestJobSchema.safeParse(FIXTURE_INGEST_JOB).success).toBe(true);
    expect(
      LibraryIngestResultSchema.safeParse(FIXTURE_INGEST_JOB.result).success,
    ).toBe(true);
  });

  it("accepts a queued ingest job without a result", () => {
    const result = LibraryIngestJobSchema.safeParse({
      ...FIXTURE_INGEST_JOB,
      status: "queued",
      stage: "upload",
      result: null,
    });
    expect(result.success).toBe(true);
  });

  it("rejects an unknown ingest job status", () => {
    const result = LibraryIngestJobSchema.safeParse({
      ...FIXTURE_INGEST_JOB,
      status: "paused",
    });
    expect(result.success).toBe(false);
  });
});

const FIXTURE_PROPOSE_POSE = {
  scene_start: 0,
  keypoints_2d: Array.from({ length: 8 }, () =>
    Array.from({ length: 17 }, (_, joint) => [joint * 4, joint * 3] as [number, number]),
  ),
  scores: Array.from({ length: 8 }, () => Array.from({ length: 17 }, () => 0.95)),
};

const FIXTURE_PROPOSE_JOB = {
  job_id: "propose-fixture",
  status: "succeeded",
  stage: "done",
  error: null,
  result: {
    frame_count: 8,
    fps: 30,
    ranges: [{ start_frame: 0, end_frame: 7 }],
    ...FIXTURE_PROPOSE_POSE,
  },
};

describe("LibraryProposeJobSchema", () => {
  it("accepts a fixture-like succeeded propose job", () => {
    expect(LibraryProposeJobSchema.safeParse(FIXTURE_PROPOSE_JOB).success).toBe(true);
    expect(
      LibraryProposeResultSchema.safeParse(FIXTURE_PROPOSE_JOB.result).success,
    ).toBe(true);
  });

  it("accepts propose results with scene-local pose fields", () => {
    const parsed = LibraryProposeResultSchema.safeParse(FIXTURE_PROPOSE_JOB.result);
    expect(parsed.success).toBe(true);
    if (!parsed.success) {
      return;
    }
    expect(parsed.data.scene_start).toBe(0);
    expect(parsed.data.keypoints_2d).toHaveLength(8);
    expect(parsed.data.keypoints_2d[0]).toHaveLength(17);
    expect(parsed.data.scores).toHaveLength(8);
    expect(parsed.data.scores[0]).toHaveLength(17);

    const job = LibraryProposeJobSchema.safeParse(FIXTURE_PROPOSE_JOB);
    expect(job.success).toBe(true);
    if (!job.success) {
      return;
    }
    expect(job.data.result?.scene_start).toBe(0);
    expect(job.data.result?.keypoints_2d).toHaveLength(8);
    expect(job.data.result?.scores).toHaveLength(8);
  });

  it("accepts a queued propose job without a result", () => {
    const result = LibraryProposeJobSchema.safeParse({
      ...FIXTURE_PROPOSE_JOB,
      status: "queued",
      stage: "upload",
      result: null,
    });
    expect(result.success).toBe(true);
  });

  it("rejects a propose result missing ranges", () => {
    const result = LibraryProposeJobSchema.safeParse({
      ...FIXTURE_PROPOSE_JOB,
      result: { frame_count: 8, fps: 30, ...FIXTURE_PROPOSE_POSE },
    });
    expect(result.success).toBe(false);
  });
});

const FIXTURE_SCENE_CUTS_JOB = {
  job_id: "scene-cuts-fixture",
  status: "succeeded",
  stage: "done",
  error: null,
  result: {
    frame_count: 120,
    fps: 30,
    scenes: [
      { start_frame: 0, end_frame: 39 },
      { start_frame: 40, end_frame: 119 },
    ],
  },
};

describe("LibrarySceneCutsJobSchema", () => {
  it("accepts a fixture-like succeeded scene-cut job", () => {
    expect(LibrarySceneCutsJobSchema.safeParse(FIXTURE_SCENE_CUTS_JOB).success).toBe(
      true,
    );
    expect(
      LibrarySceneCutsResultSchema.safeParse(FIXTURE_SCENE_CUTS_JOB.result).success,
    ).toBe(true);
  });

  it("accepts a queued scene-cut job without a result", () => {
    const result = LibrarySceneCutsJobSchema.safeParse({
      ...FIXTURE_SCENE_CUTS_JOB,
      status: "queued",
      stage: "upload",
      result: null,
    });
    expect(result.success).toBe(true);
  });

  it("rejects a scene-cut result missing scenes", () => {
    const result = LibrarySceneCutsJobSchema.safeParse({
      ...FIXTURE_SCENE_CUTS_JOB,
      result: { frame_count: 120, fps: 30 },
    });
    expect(result.success).toBe(false);
  });
});

describe("StoredMatchSchema", () => {
  it("accepts on-disk shot.json match without coaching deltas", () => {
    const result = StoredMatchSchema.safeParse({
      base_player_id: "curry",
      upper_player_id: "booker",
      base_distance: 0.12,
      upper_distance: 0.18,
    });
    expect(result.success).toBe(true);
  });
});

describe("UploadResultSchema", () => {
  it("accepts a fixture-like payload", () => {
    const result = UploadResultSchema.safeParse(FIXTURE_UPLOAD_RESULT);
    expect(result.success).toBe(true);
    expect(
      matchArraysDifferFromUser(
        FIXTURE_UPLOAD_RESULT.keypoints_2d,
        FIXTURE_UPLOAD_RESULT.match_keypoints_2d!,
      ),
    ).toBe(true);
  });

  it("rejects a missing match block", () => {
    const result = UploadResultSchema.safeParse({
      ...FIXTURE_UPLOAD_RESULT,
      match: undefined,
    });
    expect(result.success).toBe(false);
  });
});