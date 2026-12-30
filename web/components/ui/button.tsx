import { cn } from "@/lib/cn";

const VARIANT_CLASS = {
  primary: "rounded-[24px] bg-accent text-white hover:bg-accent/90",
  secondary:
    "rounded-lg border border-line bg-transparent text-ink hover:bg-transparent",
  ghost: "rounded-lg bg-transparent text-ink hover:bg-transparent",
} as const;

export type ButtonVariant = keyof typeof VARIANT_CLASS;

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
};

/** Primary violet pill, or unfilled secondary/ghost action, with a 40px minimum height. */
export function Button({
  variant = "primary",
  className,
  type = "button",
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={cn(
        "inline-flex min-h-10 items-center justify-center px-4 text-sm font-semibold",
        "outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
        "disabled:cursor-not-allowed disabled:opacity-50",
        VARIANT_CLASS[variant],
        className,
      )}
      {...props}
    />
  );
}
