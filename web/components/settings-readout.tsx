"use client";

import { useQuery } from "@tanstack/react-query";

import { fetchStatus } from "@/lib/client-api";

export function SettingsReadout() {
  const statusQuery = useQuery({
    queryKey: ["settings-status"],
    queryFn: () => fetchStatus(),
  });

  return (
    <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          Settings
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-court-muted">
          Read-only runtime configuration from the API. Values mirror{" "}
          <code className="font-mono text-xs text-court-cream">HOOP_*</code>{" "}
          environment variables on the server.
        </p>
      </header>

      {statusQuery.isLoading ? (
        <p className="mt-8 text-sm text-court-muted" role="status">
          Loading status…
        </p>
      ) : null}

      {statusQuery.isError ? (
        <p className="mt-8 text-sm text-red-300" role="alert">
          Could not load status from the API.
        </p>
      ) : null}

      {statusQuery.isSuccess ? (
        <dl className="mt-8 divide-y divide-court-line/20 rounded-xl border border-court-line/25 bg-court-wood/40">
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
      ) : null}
    </div>
  );
}

function SettingRow({ term, value }: { term: string; value: string }) {
  return (
    <div className="flex flex-col gap-1 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
      <dt className="text-sm font-medium text-court-muted">{term}</dt>
      <dd className="font-mono text-sm text-court-cream sm:text-right">{value}</dd>
    </div>
  );
}

function presenceLabel(present: boolean): string {
  return present ? "Present" : "Missing";
}