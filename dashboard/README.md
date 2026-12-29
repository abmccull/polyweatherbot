# Station Sniper Dashboard

Read-only Next.js monitor for the bot's FastAPI process. It never places orders.

## Local run

Start the API first (see the root README), then:

```bash
cd dashboard
npm install
API_BASE_URL=http://localhost:8000 \
API_BEARER_TOKEN=your-token \
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Useful checks:

```bash
npm run lint
npm run typecheck
npm run build
```

## Environment

- `API_BASE_URL`: base URL of the FastAPI monitor (`http://localhost:8000` locally).
- `API_BEARER_TOKEN`: same static bearer token configured on the API host.

The token stays on the Next.js server. Do not expose it as a `NEXT_PUBLIC_` variable.
