import { HistoryShotDetail } from "@/components/history-shot-detail";

export const instant = false;

export default async function HistoryShotPage({
  params,
}: {
  params: Promise<{ shotId: string; runId: string }>;
}) {
  const { shotId, runId } = await params;
  return <HistoryShotDetail shotId={shotId} runId={runId} />;
}