"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useMemo, useState } from "react";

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
    <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <header className="max-w-3xl">
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          History
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-court-muted">
          Browse processed shots, runs, and quality flags from the catalog.
        </p>
      </header>

      <div className="mt-6 flex flex-col gap-3 rounded-xl border border-court-line/25 bg-court-wood/40 p-4 sm:flex-row sm:flex-wrap sm:items-end">
        <FilterField label="Source type" htmlFor="history-source">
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
        </FilterField>

        <FilterField label="Player name" htmlFor="history-player">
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
        </FilterField>

        <FilterField label="Quality flag" htmlFor="history-flag">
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
        </FilterField>
      </div>

      {catalogQuery.isLoading ? (
        <p className="mt-8 text-sm text-court-muted" role="status">
          Loading catalog…
        </p>
      ) : null}

      {catalogQuery.isError ? (
        <p className="mt-8 text-sm text-red-300" role="alert">
          Could not load catalog. Check that the API is online.
        </p>
      ) : null}

      {catalogQuery.isSuccess && rows.length === 0 ? (
        <div
          className="mt-8 rounded-xl border border-dashed border-court-line/35 bg-court-floor/50 px-6 py-12 text-center"
          role="status"
        >
          <p className="text-base font-medium text-court-cream">
            No shots match these filters
          </p>
          <p className="mt-2 text-sm text-court-muted">
            Upload a clip from Creator or loosen your filters to see catalog
            rows.
          </p>
        </div>
      ) : null}

      {rows.length > 0 ? (
        <div className="mt-6 overflow-x-auto rounded-xl border border-court-line/25">
          <table className="min-w-full text-left text-sm">
            <thead className="bg-court-wood/80 text-xs uppercase tracking-wide text-court-muted">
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
            <tbody className="divide-y divide-court-line/15 bg-court-floor/30">
              {rows.map((row) => (
                <tr key={`${row.shot_id}:${row.run_id}`} className="hover:bg-court-line/5">
                  <td className="px-3 py-2.5 font-mono text-xs">
                    <Link
                      href={`/history/${row.shot_id}/${row.run_id}`}
                      className="text-court-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-court-accent"
                    >
                      {row.shot_id}
                    </Link>
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs text-court-muted">
                    {row.run_id}
                  </td>
                  <td className="px-3 py-2.5 text-court-cream">{row.source_type}</td>
                  <td className="px-3 py-2.5 text-court-cream">
                    {row.player_name ?? "—"}
                  </td>
                  <td className="px-3 py-2.5 text-xs text-court-muted">
                    {row.quality_flags.length > 0
                      ? row.quality_flags.join(", ")
                      : "—"}
                  </td>
                  <td className="px-3 py-2.5 text-xs text-court-muted">
                    {row.created_at}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs text-court-muted">
                    {row.pipeline_version}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}

function FilterField({
  label,
  htmlFor,
  children,
}: {
  label: string;
  htmlFor: string;
  children: React.ReactNode;
}) {
  return (
    <label
      htmlFor={htmlFor}
      className="flex min-w-[10rem] flex-1 flex-col gap-1.5 text-xs font-medium text-court-muted"
    >
      {label}
      {children}
    </label>
  );
}

const inputClass = cn(
  "rounded-lg border border-court-line/30 bg-court-floor px-3 py-2 text-sm text-court-cream",
  "outline-none focus-visible:ring-2 focus-visible:ring-court-accent",
);

const selectClass = inputClass;