export type PreviewFrame = {
  url: string;
  naturalWidth: number;
  naturalHeight: number;
  frameCount: number;
};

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
