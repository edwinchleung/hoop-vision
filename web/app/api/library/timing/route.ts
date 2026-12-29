import { proxyToFastAPI } from "@/lib/api";

export async function POST(request: Request) {
  return proxyToFastAPI(request, "/library/timing");
}
