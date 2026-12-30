"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useMemo, useState } from "react";

import { PageFrame } from "@/components/page-frame";
import { Badge } from "@/components/ui/badge";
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
import { Surface } from "@/components/ui/surface";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tooltip, TooltipTrigger } from "@/components/ui/tooltip";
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

      <Surface className="flex flex-col gap-4 sm:flex-row sm:flex-wrap sm:items-end">
        <Field id="history-source" label="Source type" className="min-w-[10rem] flex-1">
          <Select
            className="w-full"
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
            <SelectTrigger id="history-source" className="w-full">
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
            selectedKey={filters.qualityFlag === "" ? ALL_FLAGS : filters.qualityFlag}
            onSelectionChange={(key) => {
              const next = key === ALL_FLAGS || key == null ? "" : String(key);
              setFilters((current) => ({
                ...current,
                qualityFlag: next,
              }));
            }}
          >
            <SelectTrigger id="history-flag" className="w-full">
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
          <Table aria-label="Shot catalog">
            <TableHeader className="sticky top-0 z-10 bg-surface">
              <TableHead isRowHeader>Shot</TableHead>
              <TableHead>Run</TableHead>
              <TableHead>Source</TableHead>
              <TableHead>Player</TableHead>
              <TableHead>Quality flags</TableHead>
              <TableHead>Created</TableHead>
              <TableHead>Pipeline</TableHead>
            </TableHeader>
            <TableBody>
              {rows.map((row) => (
                <TableRow key={`${row.shot_id}:${row.run_id}`}>
                  <TableCell className="font-mono text-xs">
                    <Link
                      href={`/history/${row.shot_id}/${row.run_id}`}
                      className="text-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      {row.shot_id}
                    </Link>
                  </TableCell>
                  <TableCell className="font-mono text-xs text-muted">
                    <TooltipTrigger>
                      <span>{row.run_id}</span>
                      <Tooltip>Run {row.run_id}</Tooltip>
                    </TooltipTrigger>
                  </TableCell>
                  <TableCell className="text-ink">{row.source_type}</TableCell>
                  <TableCell className="text-ink">
                    {row.player_name ?? "—"}
                  </TableCell>
                  <TableCell className="text-xs text-muted">
                    {row.quality_flags.length > 0 ? (
                      <span className="flex flex-wrap gap-1">
                        {row.quality_flags.map((flag) => (
                          <Badge key={flag} variant="outline">
                            {flag}
                          </Badge>
                        ))}
                      </span>
                    ) : (
                      "—"
                    )}
                  </TableCell>
                  <TableCell className="text-xs text-muted">
                    {row.created_at}
                  </TableCell>
                  <TableCell className="font-mono text-xs text-muted">
                    {row.pipeline_version}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : null}
    </PageFrame>
  );
}
