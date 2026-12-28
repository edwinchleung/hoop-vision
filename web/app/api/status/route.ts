import { fetchStatus } from "@/lib/api";

export async function GET(request: Request) {
  return fetchStatus(request);
}