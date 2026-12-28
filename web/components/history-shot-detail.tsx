"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { FeatureMapGrid } from "@/components/feature-map-grid";
import { MatchCard } from "@/components/match-card";
import { PageFrame } from "@/components/page-frame";
import { PosePlayback } from "@/components/pose-playback";
import {
  fetchPose,
  fetchShotDetail,
} from "@/lib/client-api";
import {
  DELTA_FIELDS,
  MatchResultSchema,
  StoredMatchSchema,
  type ShotDetail,
} from "@/lib/contracts";

export function HistoryShotDetail({
  shotId,
  runId,
}: {
  shotId: string;
  runId: string;
}) {
  const detailQuery = useQuery({
    queryKey: ["shot-detail", shotId, runId],
    queryFn: () => fetchShotDetail(shotId, runId),
  });

  const poseQuery = useQuery({
    queryKey: ["shot-pose", shotId, runId],
    queryFn: () => fetchPose(shotId, runId),
    enabled: detailQuery.isSuccess,
  });

  if (detailQuery.isLoading) {
    return (
      <PageFrame>
        <p className="text-sm text-court-muted" role="status">
          Loading shot…
        </p>
      </PageFrame>
    );
  }

  if (detailQuery.isError) {
    const notFound =
      detailQuery.error instanceof Error &&
      detailQuery.error.message === "not_found";
    return (
      <PageFrame>
        <h1 className="text-2xl font-semibold text-court-cream">
          {notFound ? "Shot not found" : "Could not load shot"}
        </h1>
        <p className="mt-2 text-sm text-court-muted">
          {notFound
            ? "This catalog entry may have been removed or the URL is incorrect."
            : "Check that the API is online and try again."}
        </p>
        <Link
          href="/history"
          className="mt-6 inline-block text-sm text-court-accent hover:underline"
        >
          Back to History
        </Link>
      </PageFrame>
    );
  }

  if (!detailQuery.data) {
    return null;
  }

  const detail = detailQuery.data;
  const storedMatch = StoredMatchSchema.safeParse(detail.match);
  const fullMatch = MatchResultSchema.safeParse(detail.match);

  return (
    <PageFrame>
      <nav aria-label="Breadcrumb" className="text-sm text-court-muted">
        <Link href="/history" className="text-court-accent hover:underline">
          History
        </Link>
        <span className="mx-2">/</span>
        <span className="font-mono text-court-cream">{detail.shot_id}</span>
      </nav>

      <header className="mt-4">
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          {detail.shot_id}
        </h1>
        <p className="mt-1 font-mono text-sm text-court-muted">{detail.run_id}</p>
      </header>

      <MetaPanel detail={detail} />

      {storedMatch.success ? (
        <section aria-labelledby="match-heading" className="mt-8">
          <h2
            id="match-heading"
            className="text-sm font-semibold uppercase tracking-wide text-court-muted"
          >
            Match
          </h2>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <MatchCard
              title="Base"
              playerId={storedMatch.data.base_player_id}
              distance={storedMatch.data.base_distance}
            />
            <MatchCard
              title="Upper release"
              playerId={storedMatch.data.upper_player_id}
              distance={storedMatch.data.upper_distance}
            />
          </div>
          {fullMatch.success ? (
            <>
              <section aria-labelledby="coaching-heading" className="mt-6">
                <h3
                  id="coaching-heading"
                  className="text-sm font-semibold uppercase tracking-wide text-court-muted"
                >
                  Coaching notes
                </h3>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-court-cream">
                  {fullMatch.data.deltas.coaching.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              </section>
              <section aria-labelledby="deltas-heading" className="mt-6">
                <h3
                  id="deltas-heading"
                  className="text-sm font-semibold uppercase tracking-wide text-court-muted"
                >
                  Numeric deltas
                </h3>
                <dl className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {DELTA_FIELDS.map(({ key, label }) => (
                    <div
                      key={key}
                      className="flex items-center justify-between rounded-lg border border-court-line/20 bg-court-floor/40 px-3 py-2"
                    >
                      <dt className="text-sm text-court-muted">{label}</dt>
                      <dd className="font-mono text-sm tabular-nums text-court-cream">
                        {fullMatch.data.deltas[key].toFixed(3)}
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            </>
          ) : null}
        </section>
      ) : null}

      <div className="mt-8 space-y-8">
        <FeatureMapGrid title="Base features" features={detail.base_features} />
        <FeatureMapGrid
          title="Upper features"
          features={detail.upper_features}
        />
      </div>

      {poseQuery.isLoading ? (
        <p className="mt-8 text-sm text-court-muted" role="status">
          Loading pose…
        </p>
      ) : null}

      {poseQuery.isError ? (
        <p className="mt-8 text-sm text-red-300" role="alert">
          Pose playback unavailable for this run.
        </p>
      ) : null}

      {poseQuery.isSuccess ? (
        <div className="mt-8">
          <PosePlayback
            variant="single"
            keypoints={poseQuery.data.keypoints_2d}
            scores={poseQuery.data.scores}
            fps={poseQuery.data.fps}
            phases={detail.phases}
          />
        </div>
      ) : null}
    </PageFrame>
  );
}

function MetaPanel({ detail }: { detail: ShotDetail }) {
  const labelText =
    Object.keys(detail.labels).length > 0
      ? Object.entries(detail.labels)
          .map(([key, value]) => `${key}: ${value}`)
          .join(", ")
      : "—";

  return (
    <section
      aria-labelledby="meta-heading"
      className="mt-6 rounded-xl border border-court-line/25 bg-court-wood/40 p-4"
    >
      <h2
        id="meta-heading"
        className="text-sm font-semibold uppercase tracking-wide text-court-muted"
      >
        Metadata
      </h2>
      <dl className="mt-3 grid grid-cols-1 gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
        <MetaItem label="Source" value={detail.source_type} />
        <MetaItem label="Player" value={detail.player_name ?? "—"} />
        <MetaItem label="FPS" value={detail.fps.toFixed(2)} />
        <MetaItem label="Frames" value={String(detail.frame_count)} />
        <MetaItem label="Pipeline" value={detail.pipeline_version} />
        <MetaItem label="Created" value={detail.created_at} />
        <MetaItem
          label="Quality flags"
          value={
            detail.quality_flags.length > 0
              ? detail.quality_flags.join(", ")
              : "—"
          }
        />
        <MetaItem label="Labels" value={labelText} className="sm:col-span-2" />
      </dl>
    </section>
  );
}

function MetaItem({
  label,
  value,
  className,
}: {
  label: string;
  value: string;
  className?: string;
}) {
  return (
    <div className={className}>
      <dt className="text-court-muted">{label}</dt>
      <dd className="font-mono text-court-cream">{value}</dd>
    </div>
  );
}