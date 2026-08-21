# Creative Intelligence Workspace

Next.js production frontend for AI Music Director. It uses the real FastAPI contract through the local `/api/amd/*` proxy; it does not contain a fake success path.

```bash
npm install
npm run dev
```

The proxy defaults to `http://127.0.0.1:8020`. Override with `MUSIC_DIRECTOR_API_URL`.
