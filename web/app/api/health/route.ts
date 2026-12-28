import { fetchHealth } from "@/lib/api";

export async function GET() {
  return fetchHealth();
}