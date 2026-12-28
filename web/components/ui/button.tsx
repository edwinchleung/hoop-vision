import { cn } from "@/lib/cn";

const VARIANT_CLASS = {
  primary: "bg-accent text-white hover:bg-accent/90",
  secondary: "border border-line bg-surface text-ink hover:bg-canvas",
  ghost: "bg-transparent text-ink hover:bg-canvas",
} as const;

export type ButtonVariant = keyof typeof VARIANT_CLASS;

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
};

/** Primary, secondary, or ghost action with a 40px minimum height. */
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
        "inline-flex min-h-10 items-center justify-center rounded-lg px-4 text-sm font-semibold",
        "outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
        "disabled:cursor-not-allowed disabled:opacity-50",
        VARIANT_CLASS[variant],
        className,
      )}
      {...props}
    />
  );
}
