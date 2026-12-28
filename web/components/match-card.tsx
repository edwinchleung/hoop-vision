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