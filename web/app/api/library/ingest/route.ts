import { proxyToFastAPI } from "@/lib/api";

export async function POST(request: Request) {
  return proxyToFastAPI(request, "/library/ingest");
}

/** Keep GET /api/library/ingest reaching the player whose id is `ingest`. */
export async function GET(request: Request) {
  return proxyToFastAPI(request, "/library/ingest");
}
