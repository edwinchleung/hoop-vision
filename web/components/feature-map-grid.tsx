function formatFeatureValue(value: unknown): string {
  if (typeof value === "number") {
    return value.toFixed(3);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return String(value);
}

export function FeatureMapGrid({
  title,
  features,
}: {
  title: string;
  features: Record<string, unknown>;
}) {
  const entries = Object.entries(features).sort(([left], [right]) =>
    left.localeCompare(right),
  );

  if (entries.length === 0) {
    return (
      <section>
        <h2 className="text-sm font-semibold uppercase tracking-wide text-court-muted">
          {title}
        </h2>
        <p className="mt-2 text-sm text-court-muted">No features recorded.</p>
      </section>
    );
  }

  return (
    <section aria-labelledby={`${title}-heading`}>
      <h2
        id={`${title}-heading`}
        className="text-sm font-semibold uppercase tracking-wide text-court-muted"
      >
        {title}
      </h2>
      <dl className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
        {entries.map(([key, value]) => (
          <div
            key={key}
            className="flex items-center justify-between rounded-lg border border-court-line/20 bg-court-floor/40 px-3 py-2"
          >
            <dt className="text-sm text-court-muted">{key}</dt>
            <dd className="font-mono text-sm tabular-nums text-court-cream">
              {formatFeatureValue(value)}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}