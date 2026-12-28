"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense, useEffect, useState } from "react";

import { StatusBanner } from "@/components/ui/status-banner";
import { cn } from "@/lib/cn";
import { StatusSchema } from "@/lib/contracts";

const NAV = [
  { href: "/", label: "Creator" },
  { href: "/history", label: "History" },
  { href: "/library", label: "Library" },
  { href: "/settings", label: "Settings" },
] as const;

function isActive(pathname: string, href: string): boolean {
  if (href === "/") {
    return pathname === "/";
  }
  return pathname.startsWith(href);
}

export function AppShell({ children }: { children: React.ReactNode }) {
  return (
    <Suspense fallback={<AppShellFrame pathname="" />}>
      <AppShellWithPathname>{children}</AppShellWithPathname>
    </Suspense>
  );
}

function AppShellWithPathname({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return <AppShellFrame pathname={pathname}>{children}</AppShellFrame>;
}

function AppShellFrame({
  pathname,
  children,
}: {
  pathname: string;
  children?: React.ReactNode;
}) {
  const [health, setHealth] = useState<"loading" | "ok" | "down">("loading");
  const [fixture, setFixture] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function refresh() {
      try {
        const healthRes = await fetch("/api/health", { cache: "no-store" });
        if (cancelled) {
          return;
        }
        const healthText = healthRes.ok ? await healthRes.text() : "";
        setHealth(healthRes.ok && healthText === "ok" ? "ok" : "down");

        const statusRes = await fetch("/api/status", { cache: "no-store" });
        if (cancelled || !statusRes.ok) {
          return;
        }
        const body: unknown = await statusRes.json();
        const parsed = StatusSchema.safeParse(body);
        if (parsed.success) {
          setFixture(parsed.data.fixture);
        }
      } catch {
        if (!cancelled) {
          setHealth("down");
        }
      }
    }

    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, 30_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  return (
    <div className="flex min-h-full flex-col bg-canvas md:flex-row">
      <aside className="hidden w-56 shrink-0 border-r border-line bg-surface md:flex md:flex-col">
        <MotionBrand />
        <nav aria-label="Main" className="flex flex-1 flex-col gap-1 px-3 py-4">
          {NAV.map((item) => (
            <NavLink
              key={item.href}
              href={item.href}
              label={item.label}
              active={isActive(pathname, item.href)}
              className="min-h-10 rounded-lg px-3 py-2.5 text-sm font-medium"
            />
          ))}
        </nav>
        <HealthChip health={health} className="m-4" />
      </aside>

      <div className="flex min-h-0 flex-1 flex-col">
        {fixture ? <FixtureBanner /> : null}
        <header className="flex items-center justify-between border-b border-line bg-surface px-4 py-3 md:hidden">
          <MotionBrand compact />
          <HealthChip health={health} />
        </header>
        <main className="flex-1 overflow-auto pb-20 md:pb-0">{children}</main>
      </div>

      <nav
        aria-label="Main"
        className="fixed inset-x-0 bottom-0 z-20 flex border-t border-line bg-surface md:hidden"
      >
        {NAV.map((item) => (
          <NavLink
            key={item.href}
            href={item.href}
            label={item.label}
            active={isActive(pathname, item.href)}
            className="flex min-h-11 flex-1 flex-col items-center justify-center gap-1 py-2 text-xs font-medium"
          />
        ))}
      </nav>
    </div>
  );
}

function MotionBrand({ compact = false }: { compact?: boolean }) {
  return (
    <div
      className={cn(
        "border-b border-line px-4 py-4",
        compact && "border-0 px-0 py-0",
      )}
    >
      <p className="font-mono text-[10px] uppercase tracking-[0.35em] text-muted">
        HoopVision
      </p>
      <p
        className={cn(
          "font-semibold tracking-tight text-ink",
          compact ? "text-base" : "mt-1 text-lg",
        )}
      >
        Court Lab
      </p>
    </div>
  );
}

function NavLink({
  href,
  label,
  active,
  className,
}: {
  href: string;
  label: string;
  active: boolean;
  className?: string;
}) {
  return (
    <Link
      href={href}
      className={cn(
        "inline-flex items-center text-ink transition-colors outline-none",
        "focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface",
        active && "bg-accent/10 text-accent",
        !active && "hover:bg-canvas",
        className,
      )}
    >
      {label}
    </Link>
  );
}

function HealthChip({
  health,
  className,
}: {
  health: "loading" | "ok" | "down";
  className?: string;
}) {
  const label =
    health === "loading"
      ? "Checking API…"
      : health === "ok"
        ? "API online"
        : "API offline";
  const tone =
    health === "ok"
      ? "bg-success/10 text-success ring-success/30"
      : health === "down"
        ? "bg-danger/10 text-danger ring-danger/30"
        : "bg-canvas text-muted ring-line";

  return (
    <span
      className={cn(
        "inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset",
        tone,
        className,
      )}
      role="status"
    >
      <span
        className={cn(
          "size-2 rounded-full",
          health === "ok" && "bg-success",
          health === "down" && "bg-danger",
          health === "loading" && "animate-pulse bg-muted",
        )}
        aria-hidden
      />
      {label}
    </span>
  );
}

function FixtureBanner() {
  return (
    <StatusBanner tone="warning" className="rounded-none border-x-0 border-t-0 text-center">
      Fixture mode active — uploads use synthetic data without GPU weights.
    </StatusBanner>
  );
}
