"use client";

import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";

import { CatalogDataTable } from "@/components/application/data-table/data-table";
import { PageFrame } from "@/components/page-frame";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { PageHeader } from "@/components/ui/page-header";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { fetchCatalog } from "@/lib/client-api";
import {
  collectQualityFlags,
  DEFAULT_HISTORY_FILTERS,
  shotsQueryParams,
  type HistoryFilters,
  type SourceTypeFilter,
} from "@/lib/history-filters";

const ALL_FLAGS = "all";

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

      <div className="flex flex-col gap-4 border-b border-line pb-6 sm:flex-row sm:flex-wrap sm:items-end">
        <Field id="history-source" label="Source type" className="min-w-[10rem] flex-1">
          <Select
            className="w-full"
            aria-labelledby="history-source-label"
            selectedKey={filters.sourceType}
            onSelectionChange={(key) => {
              if (key === "all" || key === "phone" || key === "broadcast") {
                setFilters((current) => ({
                  ...current,
                  sourceType: key as SourceTypeFilter,
                }));
              }
            }}
          >
            <SelectTrigger
              id="history-source"
              aria-labelledby="history-source-label"
              className="w-full"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem id="all">All sources</SelectItem>
              <SelectItem id="phone">Phone</SelectItem>
              <SelectItem id="broadcast">Broadcast</SelectItem>
            </SelectContent>
          </Select>
        </Field>

        <Field id="history-player" label="Player name" className="min-w-[10rem] flex-1">
          <Input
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
          />
        </Field>

        <Field id="history-flag" label="Quality flag" className="min-w-[10rem] flex-1">
          <Select
            className="w-full"
            aria-labelledby="history-flag-label"
            selectedKey={filters.qualityFlag === "" ? ALL_FLAGS : filters.qualityFlag}
            onSelectionChange={(key) => {
              const next = key === ALL_FLAGS || key == null ? "" : String(key);
              setFilters((current) => ({
                ...current,
                qualityFlag: next,
              }));
            }}
          >
            <SelectTrigger
              id="history-flag"
              aria-labelledby="history-flag-label"
              className="w-full"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem id={ALL_FLAGS}>All flags</SelectItem>
              {flagOptions.map((flag) => (
                <SelectItem key={flag} id={flag}>
                  {flag}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
      </div>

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
          className="mt-8 border border-dashed border-line bg-canvas px-6 py-12 text-center"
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

      {rows.length > 0 ? <CatalogDataTable rows={rows} /> : null}
    </PageFrame>
  );
}
