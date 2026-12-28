import { readFileSync } from "node:fs";
import path from "node:path";

export type PlaywrightEnv = {
  baseURL: string;
  dataRoot: string;
  apiPort: number;
  webPort: number;
};

export function loadPlaywrightEnv(): PlaywrightEnv {
  const envPath = path.join(__dirname, ".playwright-env.json");
  const raw = readFileSync(envPath, "utf8");
  return JSON.parse(raw) as PlaywrightEnv;
}