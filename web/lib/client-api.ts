import {
  CatalogListSchema,
  LibraryListSchema,
  LibraryPlayerDetailSchema,
  PosePayloadSchema,
  ShotDetailSchema,
  StatusSchema,
  type CatalogRow,
  type LibraryList,
  type LibraryPlayerDetail,
  type PosePayload,
  type ShotDetail,
  type StatusPayload,
} from "@/lib/contracts";

async function parseJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    throw new Error("Invalid response from API");
  }
}

function catalogError(response: Response, body: unknown): Error {
  if (response.status === 404) {
    return new Error("not_found");
  }
  const detail =
    body &&
    typeof body === "object" &&
    "detail" in body &&
    typeof (body as { detail: unknown }).detail === "string"
      ? (body as { detail: string }).detail
      : `Request failed (${response.status})`;
  return new Error(detail);
}

export async function fetchStatus(): Promise<StatusPayload> {
  const response = await fetch("/api/status", { cache: "no-store" });
  const body = await parseJson(response);
  if (!response.ok) {
    throw new Error("Status unavailable");
  }
  const parsed = StatusSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Status payload validation failed");
  }
  return parsed.data;
}

export async function fetchCatalog(
  params: Record<string, string>,
): Promise<CatalogRow[]> {
  const search = new URLSearchParams(params);
  const query = search.toString();
  const path = query.length > 0 ? `/api/shots?${query}` : "/api/shots";
  const response = await fetch(path, { cache: "no-store" });
  const body = await parseJson(response);
  if (!response.ok) {
    throw catalogError(response, body);
  }
  const parsed = CatalogListSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Catalog payload validation failed");
  }
  return parsed.data.shots;
}

export async function fetchShotDetail(
  shotId: string,
  runId: string,
): Promise<ShotDetail> {
  const response = await fetch(`/api/shots/${shotId}/${runId}`, {
    cache: "no-store",
  });
  const body = await parseJson(response);
  if (!response.ok) {
    throw catalogError(response, body);
  }
  const parsed = ShotDetailSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Shot detail validation failed");
  }
  return parsed.data;
}

export async function fetchPose(
  shotId: string,
  runId: string,
): Promise<PosePayload> {
  const response = await fetch(`/api/shots/${shotId}/${runId}/pose`, {
    cache: "no-store",
  });
  const body = await parseJson(response);
  if (!response.ok) {
    throw catalogError(response, body);
  }
  const parsed = PosePayloadSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Pose payload validation failed");
  }
  return parsed.data;
}

export async function fetchLibraryList(): Promise<LibraryList> {
  const response = await fetch("/api/library", { cache: "no-store" });
  const body = await parseJson(response);
  if (!response.ok) {
    throw catalogError(response, body);
  }
  const parsed = LibraryListSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Library list validation failed");
  }
  return parsed.data;
}

export async function fetchLibraryPlayer(
  playerId: string,
): Promise<LibraryPlayerDetail> {
  const response = await fetch(`/api/library/${playerId}`, {
    cache: "no-store",
  });
  const body = await parseJson(response);
  if (!response.ok) {
    throw catalogError(response, body);
  }
  const parsed = LibraryPlayerDetailSchema.safeParse(body);
  if (!parsed.success) {
    throw new Error("Library player validation failed");
  }
  return parsed.data;
}