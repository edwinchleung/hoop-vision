import { cn } from "@/lib/cn";

export type SegmentedOption<T extends string> = {
  value: T;
  label: string;
};

type SegmentedControlProps<T extends string> = {
  label: string;
  value: T;
  options: readonly SegmentedOption<T>[];
  onChange: (value: T) => void;
  className?: string;
};

/** Exclusive option group with pressed-state buttons. */
export function SegmentedControl<T extends string>({
  label,
  value,
  options,
  onChange,
  className,
}: SegmentedControlProps<T>) {
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <p className="text-sm font-medium text-ink">{label}</p>
      <div
        role="group"
        aria-label={label}
        className="inline-flex w-fit rounded-lg border border-line bg-surface p-1"
      >
        {options.map((option) => {
          const selected = option.value === value;
          return (
            <button
              key={option.value}
              type="button"
              aria-pressed={selected}
              onClick={() => {
                onChange(option.value);
              }}
              className={cn(
                "min-h-10 rounded-md px-4 text-sm font-medium capitalize",
                "outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface",
                selected ? "bg-accent text-white" : "text-ink hover:bg-canvas",
              )}
            >
              {option.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
