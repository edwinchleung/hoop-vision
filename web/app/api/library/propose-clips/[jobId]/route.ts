import { proxyToFastAPI } from "@/lib/api";

type RouteContext = { params: Promise<{ jobId: string }> };

export async function GET(request: Request, context: RouteContext) {
  const { jobId } = await context.params;
  return proxyToFastAPI(request, `/library/propose-clips/${jobId}`);
}
