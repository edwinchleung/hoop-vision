# HoopVision web

Next.js App Router UI for HoopVision. The browser talks only to this app's `/api/*` routes; route handlers proxy to the FastAPI backend.

## Setup

Requires Node 20+ and [pnpm](https://pnpm.io/).

```bash
pnpm install
pnpm dev
```

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `HOOP_API_URL` | `http://127.0.0.1:8000` | Upstream HoopVision FastAPI base URL (server-side) |

## Scripts

- `pnpm dev` — development server
- `pnpm build` / `pnpm start` — production build and serve
- `pnpm test` — Vitest unit tests
- `pnpm typecheck` — TypeScript without emit
- `pnpm lint` — ESLint