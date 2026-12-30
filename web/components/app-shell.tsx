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

const NAV_LABEL_CLASS =
  "text-[14px] font-semibold uppercase tracking-[0.025em]";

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
    <div className="flex min-h-full flex-col bg-canvas">
      {fixture ? <FixtureBanner /> : null}
      <header className="sticky top-0 z-20 bg-transparent">
        <div className="mx-auto flex max-w-[1280px] items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <Wordmark />
          <nav
            aria-label="Main"
            className="hidden items-center gap-6 md:flex"
          >
            {NAV.map((item) => (
              <NavLink
                key={item.href}
                href={item.href}
                label={item.label}
                active={isActive(pathname, item.href)}
              />
            ))}
          </nav>
          <HealthStatus health={health} />
        </div>
      </header>
      <main className="flex-1 overflow-auto pb-20 md:pb-0">{children}</main>
      <nav
        aria-label="Main"
        className="fixed inset-x-0 bottom-0 z-20 flex border-t border-line bg-canvas md:hidden"
      >
        {NAV.map((item) => (
          <NavLink
            key={item.href}
            href={item.href}
            label={item.label}
            active={isActive(pathname, item.href)}
            className="flex min-h-11 flex-1 items-center justify-center py-2"
          />
        ))}
      </nav>
    </div>
  );
}

function Wordmark() {
  return (
    <Link
      href="/"
      className="inline-flex items-center gap-2 text-ink outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-canvas"
    >
      <span
        className="inline-block size-2.5 rotate-45 bg-verdant"
        aria-hidden
      />
      <span className="text-base font-semibold tracking-tight">HoopVision</span>
    </Link>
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
        "inline-flex items-center bg-transparent transition-colors outline-none",
        NAV_LABEL_CLASS,
        "focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
        active ? "text-ink" : "text-muted hover:text-silver",
        className,
      )}
    >
      {label}
    </Link>
  );
}

function HealthStatus({ health }: { health: "loading" | "ok" | "down" }) {
  const label =
    health === "loading"
      ? "Checking API…"
      : health === "ok"
        ? "API online"
        : "API offline";

  return (
    <span
      className={cn(
        "text-xs font-normal",
        health === "ok" && "text-muted",
        health === "down" && "text-danger",
        health === "loading" && "text-muted",
      )}
      role="status"
    >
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
