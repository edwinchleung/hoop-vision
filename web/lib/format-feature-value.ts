const ARRAY_PREVIEW_COUNT = 3;

function formatFeatureScalar(value: unknown): string {
  if (typeof value === "number") {
    return value.toFixed(3);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return String(value);
}

/** Format a feature-map value for compact table display. */
export function formatFeatureValue(value: unknown): string {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return "0 samples";
    }
    const preview = value
      .slice(0, ARRAY_PREVIEW_COUNT)
      .map((item) => formatFeatureScalar(item))
      .join(", ");
    const ellipsis = value.length > ARRAY_PREVIEW_COUNT ? ", …" : "";
    const noun = value.length === 1 ? "sample" : "samples";
    return `${value.length} ${noun}: ${preview}${ellipsis}`;
  }
  return formatFeatureScalar(value);
}
