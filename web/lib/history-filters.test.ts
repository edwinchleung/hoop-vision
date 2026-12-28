import { describe, expect, it } from "vitest";

import type { CatalogRow } from "@/lib/contracts";
import {
  collectQualityFlags,
  DEFAULT_HISTORY_FILTERS,
  shotsQueryParams,
} from "@/lib/history-filters";

const SAMPLE_ROW: CatalogRow = {
  shot_id: "clip-a",
  run_id: "run-1",
  schema_version: 1,
  pipeline_version: "0.2.0",
  source_type: "phone",
  player_name: "Test Player",
  fps: 30,
  frame_count: 90,
  quality_flags: ["cropped_body", "low_confidence"],
  labels: { camera_view: "sideline" },
  created_at: "2026-01-01T00:00:00Z",
};

describe("shotsQueryParams", () => {
  it("omits empty filters", () => {
    expect(shotsQueryParams(DEFAULT_HISTORY_FILTERS)).toEqual({});
  });

  it("maps active filters to API query keys", () => {
    expect(
      shotsQueryParams({
        sourceType: "broadcast",
        playerName: "  Steph  ",
        qualityFlag: "cropped_body",
      }),
    ).toEqual({
      source_type: "broadcast",
      player_name: "Steph",
      quality_flag: "cropped_body",
    });
  });
});

describe("collectQualityFlags", () => {
  it("returns sorted unique flags from rows", () => {
    const second: CatalogRow = {
      ...SAMPLE_ROW,
      shot_id: "clip-b",
      run_id: "run-2",
      quality_flags: ["cropped_body"],
    };
    expect(collectQualityFlags([SAMPLE_ROW, second])).toEqual([
      "cropped_body",
      "low_confidence",
    ]);
  });
});