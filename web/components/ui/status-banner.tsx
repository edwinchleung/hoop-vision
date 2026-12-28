import { cn } from "@/lib/cn";

const TONE_CLASS = {
  info: "border-line bg-canvas text-ink",
  warning: "border-warning/30 bg-warning/10 text-warning",
  danger: "border-danger/30 bg-danger/10 text-danger",
  success: "border-success/30 bg-success/10 text-success",
} as const;

export type StatusBannerTone = keyof typeof TONE_CLASS;

type StatusBannerProps = {
  tone?: StatusBannerTone;
  children: React.ReactNode;
  className?: string;
};

/** Status or alert banner; tone is always paired with visible text. */
export function StatusBanner({
  tone = "info",
  children,
  className,
}: StatusBannerProps) {
  const role = tone === "danger" || tone === "warning" ? "alert" : "status";
  return (
    <div
      role={role}
      className={cn("rounded-lg border px-4 py-3 text-sm", TONE_CLASS[tone], className)}
    >
      {children}
    </div>
  );
}
