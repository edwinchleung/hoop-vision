"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { LibraryIngestForm } from "@/components/library-ingest-form";
import { PageFrame } from "@/components/page-frame";
import { PageHeader } from "@/components/ui/page-header";
import { StatusBanner } from "@/components/ui/status-banner";
import { fetchLibraryList } from "@/lib/client-api";

export function LibraryBrowser() {
  const libraryQuery = useQuery({
    queryKey: ["library"],
    queryFn: () => fetchLibraryList(),
  });

  return (
    <PageFrame>
      <PageHeader
        title="Library"
        description="NBA reference players and canonical Base / Upper motion profiles."
      />

      <LibraryIngestForm />

      {libraryQuery.isLoading ? (
        <p className="text-sm text-muted" role="status">
          Loading library…
        </p>
      ) : null}

      {libraryQuery.isError ? (
        <p className="text-sm text-danger" role="alert">
          Could not load the library index.
        </p>
      ) : null}

      {libraryQuery.isSuccess && libraryQuery.data.missing ? (
        <StatusBanner tone="warning">
          <p className="text-base font-semibold text-ink">
            Library index not built
          </p>
          <p className="mt-2 max-w-xl text-sm leading-relaxed text-ink">
            The NBA motion library index (library.json) is missing under your
            data root. Build the library offline to browse reference players and
            feature summaries here.
          </p>
        </StatusBanner>
      ) : null}

      {libraryQuery.isSuccess &&
      !libraryQuery.data.missing &&
      libraryQuery.data.players.length === 0 ? (
        <p className="text-sm text-muted" role="status">
          The library index exists but lists no players yet.
        </p>
      ) : null}

      {libraryQuery.isSuccess &&
      !libraryQuery.data.missing &&
      libraryQuery.data.players.length > 0 ? (
        <ul className="divide-y divide-line border-y border-line">
          {libraryQuery.data.players.map((player) => (
            <li key={player.player_id}>
              <Link
                href={`/library/${player.player_id}`}
                className="flex flex-col gap-1 py-4 outline-none hover:text-silver focus-visible:ring-2 focus-visible:ring-accent"
              >
                <p className="text-lg font-normal text-ink">
                  {player.player_name}
                </p>
                <p className="font-mono text-sm text-saffron">
                  {player.player_id}
                </p>
              </Link>
            </li>
          ))}
        </ul>
      ) : null}
    </PageFrame>
  );
}
