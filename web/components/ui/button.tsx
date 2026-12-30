"use client";

import { cva, type VariantProps } from "class-variance-authority";
import type * as React from "react";
import {
  Button as ButtonPrimitive,
  Link as LinkPrimitive,
  type ButtonProps as ButtonPrimitiveProps,
  type LinkProps as LinkPrimitiveProps,
} from "react-aria-components";

import { cn } from "@/lib/cn";

const buttonVariants = cva(
  [
    "group/button inline-flex shrink-0 items-center justify-center whitespace-nowrap",
    "text-sm font-semibold outline-none select-none",
    "focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
    "disabled:cursor-not-allowed disabled:opacity-50",
    "[&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  ].join(" "),
  {
    variants: {
      variant: {
        primary:
          "min-h-10 rounded-[24px] bg-accent px-4 text-white hover:bg-accent/90",
        default:
          "min-h-10 rounded-[24px] bg-accent px-4 text-white hover:bg-accent/90",
        secondary:
          "min-h-10 rounded-lg border border-line bg-transparent px-4 text-ink hover:bg-transparent",
        ghost:
          "min-h-10 rounded-lg bg-transparent px-4 text-ink hover:bg-transparent",
        outline:
          "min-h-10 rounded-lg border border-line bg-transparent px-4 text-ink hover:bg-transparent",
        destructive:
          "min-h-10 rounded-lg bg-danger/15 px-4 text-danger hover:bg-danger/25",
        link: "min-h-10 bg-transparent px-0 text-saffron underline-offset-4 hover:underline",
      },
      size: {
        default: "",
        xs: "h-6 min-h-6 gap-1 rounded-md px-2 text-xs",
        sm: "h-8 min-h-8 gap-1 px-2.5 text-[0.8rem]",
        lg: "min-h-10 gap-1.5 px-4",
        icon: "size-8 min-h-8 px-0",
        "icon-xs": "size-6 min-h-6 rounded-md px-0",
        "icon-sm": "size-7 min-h-7 px-0",
        "icon-lg": "size-9 min-h-9 px-0",
      },
    },
    defaultVariants: {
      variant: "primary",
      size: "default",
    },
  },
);

export type ButtonVariant = "primary" | "secondary" | "ghost";

type ShadcnButtonVariant = NonNullable<
  VariantProps<typeof buttonVariants>["variant"]
>;

type ButtonProps = Omit<ButtonPrimitiveProps, "className"> &
  React.RefAttributes<HTMLButtonElement> & {
    variant?: ButtonVariant | ShadcnButtonVariant;
    size?: VariantProps<typeof buttonVariants>["size"];
    className?: string;
    disabled?: boolean;
    onClick?: React.MouseEventHandler<HTMLButtonElement>;
  };

/** Primary violet pill, or unfilled secondary/ghost action, with a 40px minimum height. */
export function Button({
  variant = "primary",
  size = "default",
  className,
  type = "button",
  disabled,
  isDisabled,
  onClick,
  onPress,
  ...props
}: ButtonProps) {
  return (
    <ButtonPrimitive
      data-slot="button"
      data-variant={variant}
      data-size={size}
      type={type}
      isDisabled={disabled ?? isDisabled}
      className={cn(buttonVariants({ variant, size }), className)}
      onPress={(event) => {
        onPress?.(event);
        onClick?.(event as unknown as React.MouseEvent<HTMLButtonElement>);
      }}
      {...props}
    />
  );
}

function LinkButton({
  className,
  variant = "primary",
  size = "default",
  ...props
}: Omit<LinkPrimitiveProps, "className"> &
  VariantProps<typeof buttonVariants> & {
    className?: string;
  }) {
  return (
    <LinkPrimitive
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  );
}

export { LinkButton, buttonVariants };
