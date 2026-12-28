"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useMemo, useState } from "react";

import { PageFrame } from "@/components/page-frame";
import { Field } from "@/components/ui/field";
import { PageHeader } from "@/components/ui/page-header";
import { Surface } from "@/components/ui/surface";
import { cn } from "@/lib/cn";
import { fetchCatalog } from "@/lib/client-api";
import {
  collectQualityFlags,
  DEFAULT_HISTORY_FILTERS,
  shotsQueryParams,
  type HistoryFilters,
  type SourceTypeFilter,
} from "@/lib/history-filters";

export function HistoryCatalog() {
  const [filters, setFilters] = useState<HistoryFilters>(DEFAULT_HISTORY_FILTERS);

  const listParams = useMemo(() => shotsQueryParams(filters), [filters]);
  const flagSourceParams = useMemo(
    () =>
      shotsQueryParams({
        sourceType: filters.sourceType,
        playerName: filters.playerName,
        qualityFlag: "",
      }),
    [filters.playerName, filters.sourceType],
  );

  const catalogQuery = useQuery({
    queryKey: ["catalog", listParams],
    queryFn: () => fetchCatalog(listParams),
  });

  const flagSourceQuery = useQuery({
    queryKey: ["catalog-flag-source", flagSourceParams],
    queryFn: () => fetchCatalog(flagSourceParams),
  });

  const flagOptions = useMemo(
    () => collectQualityFlags(flagSourceQuery.data ?? []),
    [flagSourceQuery.data],
  );

  const rows = catalogQuery.data ?? [];

  return (
    <PageFrame>
      <PageHeader
        title="History"
        description="Browse processed shots, runs, and quality flags from the catalog."
      />

      <Surface className="flex flex-col gap-4 sm:flex-row sm:flex-wrap sm:items-end">
        <Field id="history-source" label="Source type" className="min-w-[10rem] flex-1">
          <select
            id="history-source"
            value={filters.sourceType}
            onChange={(event) => {
              setFilters((current) => ({
                ...current,
                sourceType: event.target.value as SourceTypeFilter,
              }));
            }}
            className={selectClass}
          >
            <option value="all">All sources</option>
            <option value="phone">Phone</option>
            <option value="broadcast">Broadcast</option>
          </select>
        </Field>

        <Field id="history-player" label="Player name" className="min-w-[10rem] flex-1">
          <input
            id="history-player"
            type="search"
            value={filters.playerName}
            onChange={(event) => {
              setFilters((current) => ({
                ...current,
                playerName: event.target.value,
              }));
            }}
            placeholder="Filter by player"
            className={inputClass}
          />
        </Field>

        <Field id="history-flag" label="Quality flag" className="min-w-[10rem] flex-1">
          <select
            id="history-flag"
            value={filters.qualityFlag}
            onChange={(event) => {
              setFilters((current) => ({
                ...current,
                qualityFlag: event.target.value,
              }));
            }}
            className={selectClass}
          >
            <option value="">All flags</option>
            {flagOptions.map((flag) => (
              <option key={flag} value={flag}>
                {flag}
              </option>
            ))}
          </select>
        </Field>
      </Surface>

      {catalogQuery.isLoading ? (
        <p className="mt-8 text-sm text-muted" role="status">
          Loading catalog…
        </p>
      ) : null}

      {catalogQuery.isError ? (
        <p className="mt-8 text-sm text-danger" role="alert">
          Could not load catalog. Check that the API is online.
        </p>
      ) : null}

      {catalogQuery.isSuccess && rows.length === 0 ? (
        <div
          className="mt-8 rounded-xl border border-dashed border-line bg-surface px-6 py-12 text-center"
          role="status"
        >
          <p className="text-base font-medium text-ink">
            No shots match these filters
          </p>
          <p className="mt-2 text-sm text-muted">
            Upload a clip from Creator or loosen your filters to see catalog
            rows.
          </p>
        </div>
      ) : null}

      {rows.length > 0 ? (
        <div className="mt-6 max-h-[70vh] overflow-auto rounded-xl border border-line bg-surface">
          <table className="min-w-full text-left text-sm">
            <thead className="sticky top-0 z-10 bg-surface text-xs uppercase tracking-wide text-muted">
              <tr>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Shot
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Run
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Source
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Player
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Quality flags
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Created
                </th>
                <th scope="col" className="px-3 py-3 font-semibold">
                  Pipeline
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {rows.map((row) => (
                <tr
                  key={`${row.shot_id}:${row.run_id}`}
                  className="hover:bg-canvas"
                >
                  <td className="px-3 py-2.5 font-mono text-xs">
                    <Link
                      href={`/history/${row.shot_id}/${row.run_id}`}
                      className="text-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      {row.shot_id}
                    </Link>
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs text-muted">
                    {row.run_id}
                  </td>
                  <td className="px-3 py-2.5 text-ink">{row.source_type}</td>
                  <td className="px-3 py-2.5 text-ink">
                    {row.player_name ?? "—"}
                  </td>
                  <td className="px-3 py-2.5 text-xs text-muted">
                    {row.quality_flags.length > 0
                      ? row.quality_flags.join(", ")
                      : "—"}
                  </td>
                  <td className="px-3 py-2.5 text-xs text-muted">
                    {row.created_at}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs text-muted">
                    {row.pipeline_version}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </PageFrame>
  );
}

const inputClass = cn(
  "min-h-10 rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-ink",
  "outline-none focus-visible:ring-2 focus-visible:ring-accent",
);

const selectClass = inputClass;
