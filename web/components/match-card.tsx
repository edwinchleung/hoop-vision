export function MatchCard({
  title,
  playerId,
  distance,
}: {
  title: string;
  playerId: string;
  distance: number;
}) {
  return (
    <article className="border-b border-line py-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-saffron">
        {title}
      </p>
      <p className="mt-2 text-2xl font-normal tracking-tight text-ink">
        {playerId}
      </p>
      <p className="mt-2 font-mono text-sm tabular-nums text-muted">
        Distance {distance.toFixed(3)}
      </p>
    </article>
  );
}
