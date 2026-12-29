import "server-only";

const DEFAULT_API_URL = "http://127.0.0.1:8000";

/** Resolve the upstream HoopVision FastAPI base URL (server-only). */
export function getApiBaseUrl(): string {
  const raw = process.env.HOOP_API_URL?.trim();
  return raw && raw.length > 0 ? raw : DEFAULT_API_URL;
}

function apiUnavailable(): Response {
  return Response.json({ error: "API unavailable" }, { status: 503 });
}

function upstreamUrl(path: string, request: Request): string {
  const incoming = new URL(request.url);
  const target = new URL(path, getApiBaseUrl());
  incoming.searchParams.forEach((value, key) => {
    target.searchParams.set(key, value);
  });
  return target.toString();
}

/** Proxy method, query, and body to FastAPI while preserving status and content type. */
export async function proxyToFastAPI(
  request: Request,
  path: string,
): Promise<Response> {
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) {
    headers.set("content-type", contentType);
  }

  const init: RequestInit = {
    method: request.method,
    headers,
    cache: "no-store",
  };

  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = await request.arrayBuffer();
  }

  let upstream: Response;
  try {
    upstream = await fetch(upstreamUrl(path, request), init);
  } catch {
    return apiUnavailable();
  }

  const outHeaders = new Headers();
  const upstreamType = upstream.headers.get("content-type");
  if (upstreamType) {
    outHeaders.set("content-type", upstreamType);
  }
  const frameCount = upstream.headers.get("x-frame-count");
  if (frameCount) {
    outHeaders.set("x-frame-count", frameCount);
  }
  const fps = upstream.headers.get("x-fps");
  if (fps) {
    outHeaders.set("x-fps", fps);
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers: outHeaders,
  });
}

/** Forward GET /health and return plain-text `ok` for compose probes. */
export async function fetchHealth(): Promise<Response> {
  try {
    const upstream = await fetch(`${getApiBaseUrl()}/health`, {
      cache: "no-store",
    });
    if (!upstream.ok) {
      return Response.json({ error: "API unhealthy" }, { status: 503 });
    }
    const text = await upstream.text();
    return new Response(text, {
      status: 200,
      headers: { "content-type": "text/plain; charset=utf-8" },
    });
  } catch {
    return apiUnavailable();
  }
}

/** Forward GET /status; return 503 JSON when the API cannot be reached. */
export async function fetchStatus(request: Request): Promise<Response> {
  return proxyToFastAPI(request, "/status");
}