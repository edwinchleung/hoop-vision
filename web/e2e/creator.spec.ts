import { execSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { expect, test } from "@playwright/test";

import { mapDisplayClickToNatural } from "../lib/click-map";
import { loadPlaywrightEnv } from "./env";
import { meanAbsDiffPng, PIXEL_DIFF_THRESHOLD } from "./pixel-diff";

const REPO_ROOT = path.resolve(__dirname, "..", "..");
const GOLDEN_PATH = path.join(__dirname, "goldens", "creator-result.png");
const VIEWPORT = { width: 1000, height: 1300 };
const FIXTURE_CLIP_NAME = "clip.mp4";
const FIXTURE_BYTES = Buffer.from("fixture-bytes");

function appUrl(pathname: string): string {
  const base = loadPlaywrightEnv().baseURL.replace(/\/$/, "");
  return `${base}${pathname.startsWith("/") ? pathname : `/${pathname}`}`;
}

async function uploadFixtureClip(page: import("@playwright/test").Page) {
  const fileInput = page.locator('input[type="file"]');
  await fileInput.setInputFiles({
    name: FIXTURE_CLIP_NAME,
    mimeType: "video/mp4",
    buffer: FIXTURE_BYTES,
  });
  await expect(page.getByText(`Selected: ${FIXTURE_CLIP_NAME}`)).toBeVisible({
    timeout: 15_000,
  });
  await expect(page.getByRole("button", { name: "Process clip" })).toBeEnabled({
    timeout: 15_000,
  });
  await page.getByRole("button", { name: "Process clip" }).click();
  await expect(page.getByText("curry").first()).toBeVisible({ timeout: 60_000 });
}

function tinyMp4Buffer(): Buffer {
  const dir = mkdtempSync(path.join(tmpdir(), "hoop-mp4-"));
  const out = path.join(dir, "lock.mp4");
  execSync(
    `uv run python "${path.join(__dirname, "write_tiny_mp4.py")}" "${out}"`,
    { cwd: REPO_ROOT, stdio: "pipe" },
  );
  return readFileSync(out);
}

test.describe("Creator fixture parity", () => {
  test.use({ viewport: VIEWPORT });

  test("fixture upload shows match, coaching, warning, and dual playback", async ({
    page,
  }) => {
    await page.goto(appUrl("/"));
    await expect(page.getByRole("heading", { name: "Creator" })).toBeVisible();
    await uploadFixtureClip(page);

    await expect(page.getByText("curry").first()).toBeVisible();
    await expect(page.getByText("booker").first()).toBeVisible();
    await expect(
      page.getByText("knee bend is shallower than curry"),
    ).toBeVisible();
    await expect(page.getByText("This clip may be unscorable.")).toBeVisible();
    await expect(page.getByText("Dual playback")).toBeVisible();
    await expect(page.getByText("You", { exact: true })).toBeVisible();
    await expect(page.getByText("Match:", { exact: false })).toBeVisible();
    await expect(page.getByText("Match pose unavailable")).toHaveCount(0);
  });

  test("history lists the fixture shot after upload", async ({ page }) => {
    await page.goto(appUrl("/"));
    await uploadFixtureClip(page);

    await page.goto(appUrl("/history"));
    await expect(page.getByRole("heading", { name: "History" })).toBeVisible();
    await expect(page.getByText("clip").first()).toBeVisible({ timeout: 15_000 });
  });

  test("history detail shows stored match ids", async ({ page }) => {
    await page.goto(appUrl("/"));
    await uploadFixtureClip(page);

    await page.goto(appUrl("/history"));
    const detailPath = await page
      .getByRole("link", { name: "clip" })
      .first()
      .getAttribute("href");
    if (!detailPath) {
      throw new Error("expected history link to clip detail");
    }
    await page.goto(appUrl(detailPath));
    await expect(page.getByRole("heading", { name: "clip", exact: true })).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByRole("heading", { name: "Match" })).toBeVisible();
    await expect(page.getByText("curry").first()).toBeVisible();
    await expect(page.getByText("booker").first()).toBeVisible();
  });

  test("library lists players from library.json", async ({ page }) => {
    await page.goto(appUrl("/library"));
    await expect(page.getByRole("heading", { name: "Library" })).toBeVisible();
    await expect(page.getByText("Stephen Curry")).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByText("Devin Booker")).toBeVisible();
    await expect(page.getByText("Library index not built")).toHaveCount(0);
  });

  test("click-to-lock sends pixel coordinates on upload", async ({ page }) => {
    const mp4 = tinyMp4Buffer();
    await page.addInitScript(() => {
      const originalFetch = window.fetch.bind(window);
      window.fetch = async (
        input: RequestInfo | URL,
        init?: RequestInit,
      ): Promise<Response> => {
        const url =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.href
              : input.url;
        if (
          url.includes("/api/uploads") &&
          init?.method?.toUpperCase() === "POST" &&
          init.body instanceof FormData
        ) {
          const body = init.body;
          (
            window as unknown as {
              __hoopLastUploadClick?: {
                x: string;
                y: string;
                click_frame: string;
              };
            }
          ).__hoopLastUploadClick = {
            x: String(body.get("click_x") ?? ""),
            y: String(body.get("click_y") ?? ""),
            click_frame: String(body.get("click_frame") ?? ""),
          };
        }
        return originalFetch(input, init);
      };
    });

    await page.goto(appUrl("/"));
    await page.setInputFiles('input[type="file"]', {
      name: "lock-test.mp4",
      mimeType: "video/mp4",
      buffer: mp4,
    });
    const preview = page.getByLabel(
      "Click the shooter on the lock preview frame",
    );
    await expect(preview).toBeVisible({ timeout: 20_000 });
    await expect
      .poll(async () =>
        preview.evaluate((button) => {
          const img = button.parentElement?.querySelector("img");
          return img?.naturalWidth ?? 0;
        }),
      )
      .toBeGreaterThan(0);

    const clickPosition = { x: 120, y: 90 };
    const box = await preview.boundingBox();
    if (!box) {
      throw new Error("preview button has no layout box");
    }
    const metrics = await preview.evaluate((button) => {
      const container = button.parentElement;
      const img = container?.querySelector("img");
      if (!container || !img) {
        throw new Error("lock preview missing container or image");
      }
      const rect = container.getBoundingClientRect();
      return {
        rect: {
          left: rect.left,
          top: rect.top,
          width: rect.width,
          height: rect.height,
        },
        naturalWidth: img.naturalWidth,
        naturalHeight: img.naturalHeight,
      };
    });
    const clientX = box.x + clickPosition.x;
    const clientY = box.y + clickPosition.y;
    const expectedClick = mapDisplayClickToNatural(clientX, clientY, metrics);
    expect(expectedClick).not.toBeNull();

    await preview.click({ position: clickPosition });
    await page.getByRole("button", { name: "Process clip" }).click();

    await page.waitForFunction(() => {
      const stored = (
        window as unknown as {
          __hoopLastUploadClick?: {
            x: string;
            y: string;
            click_frame: string;
          };
        }
      ).__hoopLastUploadClick;
      return Boolean(stored?.x && stored?.y);
    });
    const click = await page.evaluate(() => {
      const stored = (
        window as unknown as {
          __hoopLastUploadClick?: {
            x: string;
            y: string;
            click_frame: string;
          };
        }
      ).__hoopLastUploadClick;
      if (!stored?.x || !stored?.y) {
        throw new Error("missing click payload");
      }
      return {
        x: Number(stored.x),
        y: Number(stored.y),
        click_frame: stored.click_frame,
      };
    });
    expect(Math.abs(click.x - expectedClick!.x)).toBeLessThanOrEqual(1);
    expect(Math.abs(click.y - expectedClick!.y)).toBeLessThanOrEqual(1);
    expect(click.click_frame).toBe("0");
  });

  test("result page matches golden screenshot", async ({ page }) => {
    await page.goto(appUrl("/"));
    await uploadFixtureClip(page);
    await expect(page.getByText("Composite match")).toBeVisible();

    const runId = `e2e-${Date.now()}`;
    const artifactDir = path.join(REPO_ROOT, "artifacts", "ui", runId);
    mkdirSync(artifactDir, { recursive: true });
    const screenshotPath = path.join(artifactDir, "creator-result.png");
    await page.screenshot({
      path: screenshotPath,
      fullPage: true,
      animations: "disabled",
    });

    let goldenExists = true;
    try {
      readFileSync(GOLDEN_PATH);
    } catch {
      goldenExists = false;
    }

    if (!goldenExists) {
      mkdirSync(path.dirname(GOLDEN_PATH), { recursive: true });
      writeFileSync(GOLDEN_PATH, readFileSync(screenshotPath));
      throw new Error(
        `wrote missing golden ${GOLDEN_PATH}; re-run after visual review`,
      );
    }

    const diff = meanAbsDiffPng(screenshotPath, GOLDEN_PATH);
    expect(diff).toBeLessThanOrEqual(PIXEL_DIFF_THRESHOLD);
  });

  // Runs last: ingest rebuilds library.json and drops the fixture players.
  test("library ingest adds a player and clears the selected clips", async ({
    page,
  }, testInfo) => {
    const mp4 = tinyMp4Buffer();
    const playerName = `Ingest Star ${testInfo.retry}`;
    const playerId = `ingest-star-${testInfo.retry}`;
    await page.goto(appUrl("/library"));
    await expect(page.getByRole("heading", { name: "Add clips" })).toBeVisible();
    await expect(page.locator('a[href^="/library/"]').first()).toBeVisible({
      timeout: 15_000,
    });

    await expect(page.getByLabel("Player ID")).toHaveCount(0);
    await expect(page.getByLabel(/license/i)).toHaveCount(0);
    await page.getByLabel("Player name (required)").fill(playerName);
    await expect(page.getByText(`Player ID: ${playerId}`)).toBeVisible();
    await page.getByLabel("Provenance").fill("club practice");
    await page.locator('input[type="file"]').setInputFiles({
      name: "ingest-star.mp4",
      mimeType: "video/mp4",
      buffer: mp4,
    });
    const selectedClip = page.getByText("Selected: ingest-star.mp4");
    await expect(selectedClip).toBeVisible();

    const video = page.locator("video");
    await expect(video).toBeVisible({ timeout: 20_000 });
    await expect
      .poll(async () =>
        video.evaluate((element) => (element as HTMLVideoElement).videoWidth),
      )
      .toBeGreaterThan(0);

    await expect(page.getByRole("heading", { name: "Camera-cut scenes" })).toBeVisible({
      timeout: 60_000,
    });
    await page
      .locator('section[aria-labelledby="scenes-heading"] button')
      .first()
      .click();

    const shooter = page.getByLabel("Click the shooter on the video");
    await expect(shooter).toBeVisible();
    await shooter.click({ position: { x: 120, y: 90 } });

    await page.getByRole("button", { name: "Find shots" }).click();
    await expect(page.getByText("Clip 1: frames 0–7")).toBeVisible({
      timeout: 30_000,
    });
    await expect(page.getByLabel("Shooter skeleton")).toBeVisible({
      timeout: 30_000,
    });

    const timeline = page.getByLabel("Clip timeline");
    const outHandle = page.getByRole("button", { name: "Drag clip out point" });
    const trackBox = await timeline.boundingBox();
    const handleBox = await outHandle.boundingBox();
    if (trackBox === null || handleBox === null) {
      throw new Error("clip timeline handles are not visible");
    }
    const handleY = handleBox.y + handleBox.height / 2;
    await page.mouse.move(handleBox.x + handleBox.width / 2, handleY);
    await page.mouse.down();
    await page.mouse.move(trackBox.x + trackBox.width * 0.55, handleY, {
      steps: 8,
    });
    await page.mouse.up();
    await expect(page.getByText("Clip 1: frames 0–7")).toHaveCount(0);
    await expect(page.getByText(/Clip 1: frames 0–[0-6]/)).toBeVisible();

    await shooter.click({ position: { x: 120, y: 90 } });

    const ingestButton = page.getByRole("button", { name: "Ingest clips" });
    await ingestButton.click();

    await expect(page.getByRole("heading", { name: "Ingest results" })).toBeVisible({
      timeout: 60_000,
    });
    await expect(page.locator(`a[href="/library/${playerId}"]`)).toContainText(playerName);
    await expect(selectedClip).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Remove clip" })).toHaveCount(0);
    await expect(ingestButton).toBeDisabled();
  });
});