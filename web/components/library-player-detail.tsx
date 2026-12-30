"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { FeatureMapGrid } from "@/components/feature-map-grid";
import { PageFrame } from "@/components/page-frame";
import { PageHeader } from "@/components/ui/page-header";
import { fetchLibraryPlayer } from "@/lib/client-api";

export function LibraryPlayerDetail({ playerId }: { playerId: string }) {
  const playerQuery = useQuery({
    queryKey: ["library-player", playerId],
    queryFn: () => fetchLibraryPlayer(playerId),
  });

  if (playerQuery.isLoading) {
    return (
      <PageFrame>
        <p className="text-sm text-muted" role="status">
          Loading player…
        </p>
      </PageFrame>
    );
  }

  if (playerQuery.isError) {
    const notFound =
      playerQuery.error instanceof Error &&
      playerQuery.error.message === "not_found";
    return (
      <PageFrame>
        <PageHeader
          title={notFound ? "Player not found" : "Could not load player"}
          description={
            notFound
              ? "This player id is not in the library index."
              : "The library may be missing or the API is offline."
          }
        />
        <Link
          href="/library"
          className="inline-block text-sm text-saffron hover:underline"
        >
          Back to Library
        </Link>
      </PageFrame>
    );
  }

  if (!playerQuery.data) {
    return null;
  }

  const player = playerQuery.data;
  const hasLatest =
    player.latest_shot_id !== null && player.latest_run_id !== null;

  return (
    <PageFrame>
      <nav aria-label="Breadcrumb" className="text-sm text-muted">
        <Link href="/library" className="text-saffron hover:underline">
          Library
        </Link>
        <span className="mx-2">/</span>
        <span className="text-ink">{player.player_name}</span>
      </nav>

      <div className="mt-4">
        <PageHeader title={player.player_name} description={player.player_id} />
      </div>

      {hasLatest ? (
        <p className="text-sm text-muted">
          Latest catalog shot:{" "}
          <Link
            href={`/history/${player.latest_shot_id}/${player.latest_run_id}`}
            className="font-mono text-saffron hover:underline"
          >
            {player.latest_shot_id} / {player.latest_run_id}
          </Link>
        </p>
      ) : (
        <p className="text-sm text-muted">
          No catalog shots are labeled with this player id yet.
        </p>
      )}

      <div className="mt-8 space-y-8">
        <FeatureMapGrid
          title="Base features"
          features={player.base_features}
        />
        <FeatureMapGrid
          title="Upper features"
          features={player.upper_features}
        />
      </div>
    </PageFrame>
  );
}
