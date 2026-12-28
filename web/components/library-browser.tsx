"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { fetchLibraryList } from "@/lib/client-api";

export function LibraryBrowser() {
  const libraryQuery = useQuery({
    queryKey: ["library"],
    queryFn: () => fetchLibraryList(),
  });

  return (
    <div className="mx-auto max-w-4xl px-4 py-8 sm:px-6">
      <header className="max-w-2xl">
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          Library
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-court-muted">
          NBA reference players and canonical Base / Upper motion profiles.
        </p>
      </header>

      {libraryQuery.isLoading ? (
        <p className="mt-8 text-sm text-court-muted" role="status">
          Loading library…
        </p>
      ) : null}

      {libraryQuery.isError ? (
        <p className="mt-8 text-sm text-red-300" role="alert">
          Could not load the library index.
        </p>
      ) : null}

      {libraryQuery.isSuccess && libraryQuery.data.missing ? (
        <div
          className="mt-8 rounded-xl border border-amber-500/35 bg-amber-500/10 px-6 py-10"
          role="status"
        >
          <p className="text-base font-semibold text-amber-100">
            Library index not built
          </p>
          <p className="mt-2 max-w-xl text-sm leading-relaxed text-amber-100/90">
            The NBA motion library index (library.json) is missing under your
            data root. Build the library offline to browse reference players and
            feature summaries here.
          </p>
        </div>
      ) : null}

      {libraryQuery.isSuccess &&
      !libraryQuery.data.missing &&
      libraryQuery.data.players.length === 0 ? (
        <p className="mt-8 text-sm text-court-muted" role="status">
          The library index exists but lists no players yet.
        </p>
      ) : null}

      {libraryQuery.isSuccess &&
      !libraryQuery.data.missing &&
      libraryQuery.data.players.length > 0 ? (
        <ul className="mt-8 grid gap-4 sm:grid-cols-2">
          {libraryQuery.data.players.map((player) => (
            <li key={player.player_id}>
              <Link
                href={`/library/${player.player_id}`}
                className="block rounded-xl border border-court-line/25 bg-court-wood/50 p-5 transition-colors hover:border-court-accent/40 hover:bg-court-wood/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-court-accent"
              >
                <p className="text-lg font-semibold text-court-cream">
                  {player.player_name}
                </p>
                <p className="mt-1 font-mono text-sm text-court-muted">
                  {player.player_id}
                </p>
              </Link>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}