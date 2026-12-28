# HoopVision web

Next.js App Router UI for HoopVision. The browser talks only to this app's `/api/*` routes; route handlers proxy to the FastAPI backend.

## Setup

Requires Node 20+ (Node 24 recommended) and [pnpm](https://pnpm.io/).

```bash
pnpm install
pnpm dev
```

Run the API separately on the host:

```bash
uv run python scripts/run_api.py
```

Docker compose publishes this app on `HOOP_PORT` (default `8501`) and sets `HOOP_API_URL=http://api:8000` for the `web` service.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `HOOP_API_URL` | `http://127.0.0.1:8000` | Upstream HoopVision FastAPI base URL (server-side) |
| `HOOP_PORT` / `PORT` | `8501` in compose | Production `next start` listen port |

Compose health checks `GET /api/health` on the web service (proxies FastAPI `/health`).

## Scripts

- `pnpm dev` — development server
- `pnpm build` / `pnpm start` — production build and serve
- `pnpm test` — Vitest unit tests
- `pnpm typecheck` — TypeScript without emit
- `pnpm lint` — ESLint