import type { HTMLAttributes, Ref } from "react";

import { cn } from "@/lib/cn";

type ChipVariant = "bold" | "subtle" | "caption";
export type ChipColor = "neutral" | "accent" | "danger";

const CHIP_COLORS: Record<ChipColor, string> = {
  neutral: "border border-line bg-canvas text-ink",
  accent: "border border-accent/40 bg-accent/15 text-ink",
  danger: "border border-danger/40 bg-danger/10 text-danger",
};

export interface ChipProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: ChipVariant;
  color?: ChipColor;
  ref?: Ref<HTMLSpanElement>;
}

const VARIANT_CLASS: Record<ChipVariant, string> = {
  bold: "py-0.5 text-sm font-medium",
  subtle: "py-1 text-sm font-medium",
  caption: "py-1 text-xs font-medium tracking-wide",
};

/** Compact label chip for table status and quality flags. */
export function Chip({
  variant = "bold",
  color = "neutral",
  className,
  ref,
  ...props
}: ChipProps) {
  return (
    <span
      ref={ref}
      className={cn(
        "inline-flex items-center justify-center rounded-md px-1.5 whitespace-nowrap",
        VARIANT_CLASS[variant],
        CHIP_COLORS[color],
        className,
      )}
      {...props}
    />
  );
}
