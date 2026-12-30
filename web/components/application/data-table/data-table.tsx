"use client";

import {
  createSortedRowModel,
  flexRender,
  rowSortingFeature,
  sortFn_alphanumeric,
  sortFn_datetime,
  sortFn_text,
  tableFeatures,
  useTable,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import Link from "next/link";
import { useMemo, useState } from "react";

import { Chip } from "@/components/base/badges/chip";
import {
  Table,
  TableBody,
  TableCell,
  TableColumn,
  TableHeader,
  TableRow,
} from "@/components/base/table/table";
import { ChevronSortDown } from "@/components/foundations/icons/chevrons";
import { Tooltip, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/cn";
import type { CatalogRow } from "@/lib/contracts";

const catalogTableFeatures = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: {
    alphanumeric: sortFn_alphanumeric,
    text: sortFn_text,
    datetime: sortFn_datetime,
  },
});

function SortChevron({ dir }: { dir: false | "asc" | "desc" }) {
  return (
    <ChevronSortDown
      className={cn(
        "size-5 shrink-0 transition-transform duration-150",
        dir === "asc" && "rotate-180",
        dir ? "text-ink" : "text-muted",
      )}
    />
  );
}

/** Sortable History catalog table with sticky headers. */
export function CatalogDataTable({ rows }: { rows: CatalogRow[] }) {
  const [sorting, setSorting] = useState<SortingState>([]);

  const columns = useMemo<ColumnDef<typeof catalogTableFeatures, CatalogRow>[]>(
    () => [
      {
        accessorKey: "shot_id",
        header: "Shot",
        cell: ({ row }) => (
          <Link
            href={`/history/${row.original.shot_id}/${row.original.run_id}`}
            className="font-mono text-xs text-saffron underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            {row.original.shot_id}
          </Link>
        ),
      },
      {
        accessorKey: "run_id",
        header: "Run",
        cell: ({ row }) => (
          <TooltipTrigger>
            <span className="font-mono text-xs text-muted">
              {row.original.run_id}
            </span>
            <Tooltip>Run {row.original.run_id}</Tooltip>
          </TooltipTrigger>
        ),
      },
      {
        accessorKey: "source_type",
        header: "Source",
        cell: ({ row }) => (
          <span className="text-ink">{row.original.source_type}</span>
        ),
      },
      {
        accessorKey: "player_name",
        header: "Player",
        cell: ({ row }) => (
          <span className="text-ink">{row.original.player_name ?? "—"}</span>
        ),
      },
      {
        id: "quality_flags",
        accessorFn: (row) => row.quality_flags.join(", "),
        header: "Quality flags",
        enableSorting: false,
        cell: ({ row }) =>
          row.original.quality_flags.length > 0 ? (
            <span className="flex flex-wrap gap-1">
              {row.original.quality_flags.map((flag) => (
                <Chip key={flag} variant="caption">
                  {flag}
                </Chip>
              ))}
            </span>
          ) : (
            <span className="text-xs text-muted">—</span>
          ),
      },
      {
        accessorKey: "created_at",
        header: "Created",
        cell: ({ row }) => (
          <span className="text-xs text-muted">{row.original.created_at}</span>
        ),
      },
      {
        accessorKey: "pipeline_version",
        header: "Pipeline",
        cell: ({ row }) => (
          <span className="font-mono text-xs text-muted">
            {row.original.pipeline_version}
          </span>
        ),
      },
    ],
    [],
  );

  const table = useTable({
    features: catalogTableFeatures,
    data: rows,
    columns,
    getRowId: (row) => `${row.shot_id}:${row.run_id}`,
    state: { sorting },
    onSortingChange: setSorting,
  });

  const headers = table.getHeaderGroups()[0]?.headers ?? [];

  return (
    <div className="mt-6 overflow-hidden rounded-xl border border-line bg-surface">
      <Table
        aria-label="Shot catalog"
        size="sm"
        containerClassName="max-h-[70vh] overflow-auto"
      >
        <TableHeader>
          {headers.map((header) => {
            const canSort = header.column.getCanSort();
            const label = flexRender(
              header.column.columnDef.header,
              header.getContext(),
            );
            return (
              <TableColumn
                key={header.id}
                id={header.id}
                isRowHeader={header.column.id === "shot_id"}
              >
                {canSort ? (
                  <button
                    type="button"
                    onClick={header.column.getToggleSortingHandler()}
                    className="flex cursor-pointer items-center gap-0.5"
                  >
                    {label}
                    <SortChevron dir={header.column.getIsSorted()} />
                  </button>
                ) : (
                  label
                )}
              </TableColumn>
            );
          })}
        </TableHeader>
        <TableBody>
          {table.getRowModel().rows.map((row) => (
            <TableRow key={row.id} id={row.id}>
              {row.getAllCells().map((cell) => (
                <TableCell key={cell.id}>
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}
