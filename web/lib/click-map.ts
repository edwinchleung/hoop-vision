export type NaturalPoint = { x: number; y: number };

export type DisplayImageMetrics = {
  rect: Pick<DOMRect, "left" | "top" | "width" | "height">;
  naturalWidth: number;
  naturalHeight: number;
};

/** Map a click on an object-fit: contain image to natural pixel coordinates. */
export function mapDisplayClickToNatural(
  clientX: number,
  clientY: number,
  metrics: DisplayImageMetrics,
): NaturalPoint | null {
  const { rect, naturalWidth, naturalHeight } = metrics;
  if (
    rect.width <= 0 ||
    rect.height <= 0 ||
    naturalWidth <= 0 ||
    naturalHeight <= 0
  ) {
    return null;
  }

  const scale = Math.min(
    rect.width / naturalWidth,
    rect.height / naturalHeight,
  );
  const drawnWidth = naturalWidth * scale;
  const drawnHeight = naturalHeight * scale;
  const offsetX = rect.left + (rect.width - drawnWidth) / 2;
  const offsetY = rect.top + (rect.height - drawnHeight) / 2;

  const localX = clientX - offsetX;
  const localY = clientY - offsetY;
  if (
    localX < 0 ||
    localY < 0 ||
    localX > drawnWidth ||
    localY > drawnHeight
  ) {
    return null;
  }

  return {
    x: (localX / drawnWidth) * naturalWidth,
    y: (localY / drawnHeight) * naturalHeight,
  };
}

/** Position a marker on the displayed image from natural coordinates. */
export function mapNaturalToDisplayPercent(
  naturalX: number,
  naturalY: number,
  metrics: Omit<DisplayImageMetrics, "rect"> & {
    displayWidth: number;
    displayHeight: number;
  },
): { leftPercent: number; topPercent: number } | null {
  const { naturalWidth, naturalHeight, displayWidth, displayHeight } = metrics;
  if (
    naturalWidth <= 0 ||
    naturalHeight <= 0 ||
    displayWidth <= 0 ||
    displayHeight <= 0
  ) {
    return null;
  }
  const scale = Math.min(
    displayWidth / naturalWidth,
    displayHeight / naturalHeight,
  );
  const drawnWidth = naturalWidth * scale;
  const drawnHeight = naturalHeight * scale;
  const offsetX = (displayWidth - drawnWidth) / 2;
  const offsetY = (displayHeight - drawnHeight) / 2;
  const displayX = naturalX * scale + offsetX;
  const displayY = naturalY * scale + offsetY;
  return {
    leftPercent: (displayX / displayWidth) * 100,
    topPercent: (displayY / displayHeight) * 100,
  };
}