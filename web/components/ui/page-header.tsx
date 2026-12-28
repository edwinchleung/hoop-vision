type PageHeaderProps = {
  title: string;
  description?: string;
};

/** Page title with an optional one-line purpose. */
export function PageHeader({ title, description }: PageHeaderProps) {
  return (
    <header className="mb-8">
      <h1 className="text-2xl font-semibold tracking-tight text-ink">{title}</h1>
      {description ? (
        <p className="mt-2 max-w-2xl text-base leading-relaxed text-muted">
          {description}
        </p>
      ) : null}
    </header>
  );
}
