import {
  spawn,
  spawnSync,
  type ChildProcessWithoutNullStreams,
} from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";

const REPO_ROOT = path.resolve(__dirname, "..", "..");
const WEB_ROOT = path.join(REPO_ROOT, "web");
const ENV_PATH = path.join(WEB_ROOT, "e2e", ".playwright-env.json");

type PlaywrightEnv = {
  baseURL: string;
  dataRoot: string;
  apiPort: number;
  webPort: number;
};

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.listen(0, "localhost", () => {
      const address = server.address();
      if (!address || typeof address === "string") {
        server.close();
        reject(new Error("could not allocate port"));
        return;
      }
      const port = address.port;
      server.close(() => {
        resolve(port);
      });
    });
    server.on("error", reject);
  });
}

async function waitForOk(url: string, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (response.ok) {
        return;
      }
    } catch {
      /* retry */
    }
    await new Promise((resolve) => {
      setTimeout(resolve, 250);
    });
  }
  throw new Error(`timed out waiting for ${url}`);
}

function spawnLogged(
  command: string,
  args: string[],
  options: { cwd: string; env: NodeJS.ProcessEnv },
): ChildProcessWithoutNullStreams {
  const isWin = process.platform === "win32";
  return spawn(command, args, {
    ...options,
    stdio: "pipe",
    shell: isWin,
    detached: !isWin,
  });
}

function writeLibraryIndex(dataRoot: string): void {
  const libraryDir = path.join(dataRoot, "library");
  mkdirSync(libraryDir, { recursive: true });
  const index = {
    players: [
      {
        player_id: "curry",
        player_name: "Stephen Curry",
        base_features: { hip_drop: 0.1 },
        upper_features: { release_angle: 45.0 },
      },
      {
        player_id: "booker",
        player_name: "Devin Booker",
        base_features: { hip_drop: 0.12 },
        upper_features: { release_angle: 44.0 },
      },
    ],
  };
  writeFileSync(
    path.join(libraryDir, "library.json"),
    JSON.stringify(index),
    "utf8",
  );
}

let apiProcess: ChildProcessWithoutNullStreams | null = null;
let webProcess: ChildProcessWithoutNullStreams | null = null;

function signalProcessTree(
  proc: ChildProcessWithoutNullStreams,
  signal: NodeJS.Signals,
): void {
  if (proc.pid === undefined) {
    return;
  }
  if (process.platform === "win32") {
    if (signal === "SIGTERM" || signal === "SIGKILL") {
      spawnSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], {
        stdio: "ignore",
      });
    }
    return;
  }
  try {
    process.kill(-proc.pid, signal);
  } catch {
    try {
      proc.kill(signal);
    } catch {
      /* already exited */
    }
  }
}

async function killProcessTree(
  proc: ChildProcessWithoutNullStreams | null,
): Promise<void> {
  if (!proc || proc.killed || proc.pid === undefined) {
    return;
  }
  signalProcessTree(proc, "SIGTERM");
  await new Promise((resolve) => {
    setTimeout(resolve, 500);
  });
  signalProcessTree(proc, "SIGKILL");
}

export default async function globalSetup(): Promise<() => Promise<void>> {
  const dataRoot = mkdtempSync(path.join(tmpdir(), "hoop-e2e-data-"));
  writeLibraryIndex(dataRoot);

  const apiPort = await freePort();
  const webPort = await freePort();

  apiProcess = spawnLogged(
    "uv",
    ["run", "python", "scripts/run_api.py", "--port", String(apiPort)],
    {
      cwd: REPO_ROOT,
      env: {
        ...process.env,
        HOOP_UI_FIXTURE: "1",
        HOOP_DATA_ROOT: dataRoot,
      },
    },
  );

  webProcess = spawnLogged(
    "pnpm",
    ["exec", "next", "dev", "--port", String(webPort)],
    {
      cwd: WEB_ROOT,
      env: {
        ...process.env,
        HOOP_API_URL: `http://localhost:${apiPort}`,
      },
    },
  );

  apiProcess.stderr.on("data", (chunk: Buffer) => {
    process.stderr.write(`[api] ${chunk}`);
  });
  webProcess.stderr.on("data", (chunk: Buffer) => {
    process.stderr.write(`[web] ${chunk}`);
  });

  await waitForOk(`http://localhost:${apiPort}/health`, 60_000);
  await waitForOk(`http://localhost:${webPort}/api/health`, 120_000);

  const env: PlaywrightEnv = {
    baseURL: `http://localhost:${webPort}`,
    dataRoot,
    apiPort,
    webPort,
  };
  writeFileSync(ENV_PATH, JSON.stringify(env), "utf8");
  process.env.HOOP_E2E_BASE_URL = env.baseURL;

  return async () => {
    await killProcessTree(webProcess);
    await killProcessTree(apiProcess);
    webProcess = null;
    apiProcess = null;
  };
}