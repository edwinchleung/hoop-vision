"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { FeatureMapGrid } from "@/components/feature-map-grid";
import { fetchLibraryPlayer } from "@/lib/client-api";

export function LibraryPlayerDetail({ playerId }: { playerId: string }) {
  const playerQuery = useQuery({
    queryKey: ["library-player", playerId],
    queryFn: () => fetchLibraryPlayer(playerId),
  });

  if (playerQuery.isLoading) {
    return (
      <PageFrame>
        <p className="text-sm text-court-muted" role="status">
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
        <h1 className="text-2xl font-semibold text-court-cream">
          {notFound ? "Player not found" : "Could not load player"}
        </h1>
        <p className="mt-2 text-sm text-court-muted">
          {notFound
            ? "This player id is not in the library index."
            : "The library may be missing or the API is offline."}
        </p>
        <Link
          href="/library"
          className="mt-6 inline-block text-sm text-court-accent hover:underline"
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
      <nav aria-label="Breadcrumb" className="text-sm text-court-muted">
        <Link href="/library" className="text-court-accent hover:underline">
          Library
        </Link>
        <span className="mx-2">/</span>
        <span className="text-court-cream">{player.player_name}</span>
      </nav>

      <header className="mt-4">
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          {player.player_name}
        </h1>
        <p className="mt-1 font-mono text-sm text-court-muted">
          {player.player_id}
        </p>
      </header>

      {hasLatest ? (
        <p className="mt-4 text-sm text-court-muted">
          Latest catalog shot:{" "}
          <Link
            href={`/history/${player.latest_shot_id}/${player.latest_run_id}`}
            className="font-mono text-court-accent hover:underline"
          >
            {player.latest_shot_id} / {player.latest_run_id}
          </Link>
        </p>
      ) : (
        <p className="mt-4 text-sm text-court-muted">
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

function PageFrame({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6">{children}</div>
  );
}