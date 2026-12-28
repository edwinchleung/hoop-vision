"use client";

import { useQuery } from "@tanstack/react-query";

import { PageFrame } from "@/components/page-frame";
import { PageHeader } from "@/components/ui/page-header";
import { Surface } from "@/components/ui/surface";
import { fetchStatus } from "@/lib/client-api";

export function SettingsReadout() {
  const statusQuery = useQuery({
    queryKey: ["settings-status"],
    queryFn: () => fetchStatus(),
  });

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
        <Surface className="p-0">
          <dl className="divide-y divide-line">
            <SettingRow
              term="HOOP_DATA_ROOT"
              value={statusQuery.data.data_root}
            />
            <SettingRow
              term="HOOP_MODEL_ROOT"
              value={statusQuery.data.model_root}
            />
            <SettingRow term="HOOP_DEVICE" value={statusQuery.data.device} />
            <SettingRow
              term="Fixture mode"
              value={statusQuery.data.fixture ? "On" : "Off"}
            />
            <SettingRow
              term="Players detector weights"
              value={presenceLabel(statusQuery.data.models.players)}
            />
            <SettingRow
              term="Ball detector weights"
              value={presenceLabel(statusQuery.data.models.ball)}
            />
            <SettingRow
              term="Pose model weights"
              value={presenceLabel(statusQuery.data.models.pose)}
            />
            <SettingRow
              term="Library index"
              value={presenceLabel(statusQuery.data.library)}
            />
            <SettingRow
              term="Pipeline version"
              value={statusQuery.data.pipeline_version}
            />
          </dl>
        </Surface>
      ) : null}
    </PageFrame>
  );
}

function SettingRow({ term, value }: { term: string; value: string }) {
  return (
    <div className="flex flex-col gap-1 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
      <dt className="text-sm font-medium text-muted">{term}</dt>
      <dd className="font-mono text-sm text-ink sm:text-right">{value}</dd>
    </div>
  );
}

function presenceLabel(present: boolean): string {
  return present ? "Present" : "Missing";
}
