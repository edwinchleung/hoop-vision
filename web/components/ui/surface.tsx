import { cn } from "@/lib/cn";

type SurfaceProps = React.HTMLAttributes<HTMLDivElement>;

/** White panel with a line border and consistent padding. */
export function Surface({ className, children, ...props }: SurfaceProps) {
  return (
    <div
      className={cn("rounded-xl border border-line bg-surface p-4", className)}
      {...props}
    >
      {children}
    </div>
  );
}
