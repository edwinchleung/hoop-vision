import { LibraryPlayerDetail } from "@/components/library-player-detail";

export default async function LibraryPlayerPage({
  params,
}: {
  params: Promise<{ playerId: string }>;
}) {
  const { playerId } = await params;
  return <LibraryPlayerDetail playerId={playerId} />;
}