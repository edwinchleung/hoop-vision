"use client";

import { useQuery } from "@tanstack/react-query";

import { Chip } from "@/components/base/badges/chip";
import {
  Table,
  TableBody,
  TableCell,
  TableColumn,
  TableHeader,
  TableRow,
} from "@/components/base/table/table";
import { PageFrame } from "@/components/page-frame";
import { PageHeader } from "@/components/ui/page-header";
import { fetchStatus } from "@/lib/client-api";

type SettingItem = {
  id: string;
  term: string;
  value: string;
  badge?: boolean;
};

export function SettingsReadout() {
  const statusQuery = useQuery({
    queryKey: ["settings-status"],
    queryFn: () => fetchStatus(),
  });

  const rows: SettingItem[] = statusQuery.data
    ? [
        {
          id: "data-root",
          term: "HOOP_DATA_ROOT",
          value: statusQuery.data.data_root,
        },
        {
          id: "model-root",
          term: "HOOP_MODEL_ROOT",
          value: statusQuery.data.model_root,
        },
        { id: "device", term: "HOOP_DEVICE", value: statusQuery.data.device },
        {
          id: "fixture",
          term: "Fixture mode",
          value: statusQuery.data.fixture ? "On" : "Off",
        },
        {
          id: "players",
          term: "Players detector weights",
          value: presenceLabel(statusQuery.data.models.players),
          badge: true,
        },
        {
          id: "ball",
          term: "Ball detector weights",
          value: presenceLabel(statusQuery.data.models.ball),
          badge: true,
        },
        {
          id: "pose",
          term: "Pose model weights",
          value: presenceLabel(statusQuery.data.models.pose),
          badge: true,
        },
        {
          id: "library",
          term: "Library index",
          value: presenceLabel(statusQuery.data.library),
          badge: true,
        },
        {
          id: "pipeline",
          term: "Pipeline version",
          value: statusQuery.data.pipeline_version,
        },
      ]
    : [];

  return (
    <PageFrame>
      <PageHeader
        title="Settings"
        description="Read-only runtime configuration from the API. Values mirror HOOP_* environment variables on the server."
      />

      {statusQuery.isLoading ? (
        <p className="text-sm text-muted" role="status">
          Loading status…
        </p>
      ) : null}

      {statusQuery.isError ? (
        <p className="text-sm text-danger" role="alert">
          Could not load status from the API.
        </p>
      ) : null}

      {statusQuery.isSuccess ? (
        <div className="overflow-hidden rounded-xl border border-line bg-surface">
          <Table aria-label="Runtime settings" size="sm">
            <TableHeader>
              <TableColumn isRowHeader>Setting</TableColumn>
              <TableColumn>Value</TableColumn>
            </TableHeader>
            <TableBody>
              {rows.map((row) => (
                <TableRow key={row.id} id={row.id}>
                  <TableCell className="text-sm text-muted">{row.term}</TableCell>
                  <TableCell className="font-mono text-sm text-ink">
                    {row.badge ? (
                      <Chip
                        variant="caption"
                        color={row.value === "Missing" ? "danger" : "neutral"}
                      >
                        {row.value}
                      </Chip>
                    ) : (
                      row.value
                    )}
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

function presenceLabel(present: boolean): string {
  return present ? "Present" : "Missing";
}
