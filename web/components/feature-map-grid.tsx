import {
  Table,
  TableBody,
  TableCell,
  TableColumn,
  TableHeader,
  TableRow,
} from "@/components/base/table/table";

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
        <h2 className="text-sm font-semibold uppercase tracking-wide text-muted">
          {title}
        </h2>
        <p className="mt-2 text-sm text-muted">No features recorded.</p>
      </section>
    );
  }

  return (
    <section aria-labelledby={`${title}-heading`}>
      <h2
        id={`${title}-heading`}
        className="text-sm font-semibold uppercase tracking-wide text-muted"
      >
        {title}
      </h2>
      <div className="mt-3 overflow-hidden rounded-xl border border-line bg-surface">
        <Table aria-label={title} size="sm">
          <TableHeader>
            <TableColumn isRowHeader>Feature</TableColumn>
            <TableColumn>Value</TableColumn>
          </TableHeader>
          <TableBody>
            {entries.map(([key, value]) => (
              <TableRow key={key} id={key}>
                <TableCell className="text-sm text-muted">{key}</TableCell>
                <TableCell className="font-mono text-sm tabular-nums text-ink">
                  {formatFeatureValue(value)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </section>
  );
}
