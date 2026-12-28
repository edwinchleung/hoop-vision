import { proxyToFastAPI } from "@/lib/api";

export async function GET(request: Request) {
  return proxyToFastAPI(request, "/library");
}