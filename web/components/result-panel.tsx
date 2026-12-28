"use client";

import {
  DELTA_FIELDS,
  type UploadResult,
} from "@/lib/contracts";

import { PosePlayback } from "@/components/pose-playback";

export function ResultPanel({ result }: { result: UploadResult }) {
  const { match, warning } = result;
  const deltas = match.deltas;

  return (
    <div className="space-y-6">
      {warning ? (
        <div
          className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-100"
          role="status"
        >
          {warning}
        </div>
      ) : null}

      <section aria-labelledby="composite-heading">
        <h2
          id="composite-heading"
          className="text-sm font-semibold uppercase tracking-wide text-court-muted"
        >
          Composite match
        </h2>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <MatchCard
            title="Base"
            playerId={match.base_player_id}
            distance={match.base_distance}
          />
          <MatchCard
            title="Upper release"
            playerId={match.upper_player_id}
            distance={match.upper_distance}
          />
        </div>
      </section>

      <section aria-labelledby="coaching-heading">
        <h2
          id="coaching-heading"
          className="text-sm font-semibold uppercase tracking-wide text-court-muted"
        >
          Coaching notes
        </h2>
        <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-court-cream">
          {deltas.coaching.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="deltas-heading">
        <h2
          id="deltas-heading"
          className="text-sm font-semibold uppercase tracking-wide text-court-muted"
        >
          Numeric deltas
        </h2>
        <dl className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
          {DELTA_FIELDS.map(({ key, label }) => (
            <div
              key={key}
              className="flex items-center justify-between rounded-lg border border-court-line/20 bg-court-floor/40 px-3 py-2"
            >
              <dt className="text-sm text-court-muted">{label}</dt>
              <dd className="font-mono text-sm tabular-nums text-court-cream">
                {formatDelta(deltas[key])}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <PosePlayback
        keypoints={result.keypoints_2d}
        scores={result.scores}
        fps={result.fps}
        matchPosePlaceholder={result.match_pose_placeholder}
        matchKeypoints={result.match_keypoints_2d}
        matchScores={result.match_scores}
        matchLabel={`Match: ${match.upper_player_id}`}
      />
    </div>
  );
}

function MatchCard({
  title,
  playerId,
  distance,
}: {
  title: string;
  playerId: string;
  distance: number;
}) {
  return (
    <article className="rounded-xl border border-court-line/25 bg-court-wood/60 p-4">
      <p className="text-xs font-semibold uppercase tracking-wide text-court-muted">
        {title}
      </p>
      <p className="mt-1 text-lg font-semibold text-court-cream">{playerId}</p>
      <p className="mt-2 font-mono text-sm text-court-muted">
        Distance {distance.toFixed(3)}
      </p>
    </article>
  );
}

function formatDelta(value: number): string {
  return value.toFixed(3);
}