import type { CatalogRow } from "@/lib/contracts";

export type SourceTypeFilter = "all" | "phone" | "broadcast";

export type HistoryFilters = {
  sourceType: SourceTypeFilter;
  playerName: string;
  qualityFlag: string;
};

export const DEFAULT_HISTORY_FILTERS: HistoryFilters = {
  sourceType: "all",
  playerName: "",
  qualityFlag: "",
};

/** Build query string params for GET /api/shots from UI filters. */
export function shotsQueryParams(
  filters: HistoryFilters,
): Record<string, string> {
  const params: Record<string, string> = {};
  if (filters.sourceType !== "all") {
    params.source_type = filters.sourceType;
  }
  const player = filters.playerName.trim();
  if (player.length > 0) {
    params.player_name = player;
  }
  const flag = filters.qualityFlag.trim();
  if (flag.length > 0) {
    params.quality_flag = flag;
  }
  return params;
}

/** Unique quality flags from catalog rows, sorted for stable UI options. */
export function collectQualityFlags(rows: CatalogRow[]): string[] {
  const flags = new Set<string>();
  for (const row of rows) {
    for (const flag of row.quality_flags) {
      flags.add(flag);
    }
  }
  return [...flags].sort((left, right) => left.localeCompare(right));
}