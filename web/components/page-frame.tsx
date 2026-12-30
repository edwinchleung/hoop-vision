export function PageFrame({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-[1280px] px-4 py-8 sm:px-6">{children}</div>
  );
}
