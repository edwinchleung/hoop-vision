export type PreviewFrame = {
  url: string;
  naturalWidth: number;
  naturalHeight: number;
  frameCount: number;
};

export type ClipTiming = {
  fps: number;
  frameCount: number;
};

async function readApiError(response: Response, fallback: string): Promise<string> {
  const text = await response.text();
  try {
    const body = JSON.parse(text) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim() !== "") {
      return body.detail;
    }
  } catch {
    // Keep the raw body when the API did not return JSON.
  }
  return text || fallback;
}

/** Read fps and frame count from `/api/library/timing` for a Library highlight. */
export async function fetchClipTiming(file: File): Promise<ClipTiming> {
  const form = new FormData();
  form.append("file", file, file.name);
  const response = await fetch("/api/library/timing", { method: "POST", body: form });
  if (!response.ok) {
    throw new Error(await readApiError(response, "Preview unavailable for this clip."));
  }
  const body = (await response.json()) as { fps?: unknown; frame_count?: unknown };
  const fps = typeof body.fps === "number" ? body.fps : Number(body.fps);
  const frameCount =
    typeof body.frame_count === "number" ? body.frame_count : Number(body.frame_count);
  if (!Number.isFinite(fps) || fps <= 0 || !Number.isFinite(frameCount) || frameCount <= 0) {
    throw new Error("Preview metadata missing fps or frame count.");
  }
  return { fps, frameCount: Math.round(frameCount) };
}

/** Load one decoded preview frame for a clip; the caller revokes the object URL. */
export async function fetchPreview(file: File, frameIndex: number): Promise<PreviewFrame> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("frame", String(frameIndex));
  const response = await fetch("/api/preview", { method: "POST", body: form });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "Preview unavailable for this clip.");
  }
  const frameCountHeader = response.headers.get("x-frame-count");
  const frameCount = frameCountHeader ? Number(frameCountHeader) : 1;
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const dimensions = await loadImageSize(url);
  return {
    url,
    ...dimensions,
    frameCount: Number.isFinite(frameCount) && frameCount > 0 ? frameCount : 1,
  };
}

function loadImageSize(url: string): Promise<{
  naturalWidth: number;
  naturalHeight: number;
}> {
  return new Promise((resolve, reject) => {
    const image = new window.Image();
    image.onload = () => {
      resolve({
        naturalWidth: image.naturalWidth,
        naturalHeight: image.naturalHeight,
      });
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Failed to decode preview image"));
    };
    image.src = url;
  });
}
