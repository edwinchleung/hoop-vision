import { proxyToFastAPI } from "@/lib/api";

export async function POST(request: Request) {
  return proxyToFastAPI(request, "/library/propose-clips");
}

/** Keep GET /api/library/propose-clips from being captured as a player id. */
export async function GET(request: Request) {
  return proxyToFastAPI(request, "/library/propose-clips");
}
