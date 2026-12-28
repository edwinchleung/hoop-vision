import { proxyToFastAPI } from "@/lib/api";

type RouteContext = { params: Promise<{ shotId: string; runId: string }> };

export async function GET(request: Request, context: RouteContext) {
  const { shotId, runId } = await context.params;
  return proxyToFastAPI(request, `/frames/${shotId}/${runId}/preview`);
}