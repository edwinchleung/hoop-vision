import { proxyToFastAPI } from "@/lib/api";

type RouteContext = { params: Promise<{ playerId: string }> };

export async function GET(request: Request, context: RouteContext) {
  const { playerId } = await context.params;
  return proxyToFastAPI(request, `/library/${playerId}`);
}