import { Surface } from "@/components/ui/surface";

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
    <Surface>
      <article>
        <p className="text-xs font-semibold uppercase tracking-wide text-muted">
          {title}
        </p>
        <p className="mt-2 text-2xl font-semibold tracking-tight text-ink">
          {playerId}
        </p>
        <p className="mt-2 font-mono text-sm tabular-nums text-muted">
          Distance {distance.toFixed(3)}
        </p>
      </article>
    </Surface>
  );
}
