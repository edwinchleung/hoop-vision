type PageHeaderProps = {
  title: string;
  description?: string;
};

/** Page title with an optional one-line purpose. */
export function PageHeader({ title, description }: PageHeaderProps) {
  return (
    <header className="mb-8">
      <h1 className="text-[42px] font-normal leading-none tracking-[-0.03em] text-ink sm:text-[48px]">
        {title}
      </h1>
      {description ? (
        <p className="mt-3 max-w-2xl text-[18px] font-extralight leading-relaxed text-silver">
          {description}
        </p>
      ) : null}
    </header>
  );
}
