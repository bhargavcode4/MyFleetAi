# Railway Deployment

This app deploys as a **single service** — the FastAPI backend serves both the
REST API and the dashboard (`frontend/index.html`) from the same process.
No separate frontend service or `API_BASE` environment variable is needed.

## Deploy Steps

1. Create a new Railway project.
2. Connect this GitHub repository.
3. Railway will detect `Dockerfile` and `railway.json` automatically and use
   the Dockerfile builder — no manual build configuration needed.
4. No environment variables are required (no API keys, no database URLs).
5. Deploy.

## Start Command

Already configured in `railway.json`:
```bash
sh -c 'uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}'
```

> **Note:** the command must be wrapped in `sh -c '...'`. Railway's custom
> start command does not always expand `${PORT:-8000}` on its own — without
> the `sh -c` wrapper this fails with
> `Error: Invalid value for '--port': '${PORT:-8000}' is not a valid integer`.
> If you ever override the start command manually in the Railway UI
> (Settings → Deploy → Custom Start Command), use this same wrapped form.

## Set the Public Domain

Go to **Settings → Networking → Generate Domain**. Enter the port your app
is actually listening on — check the **Deploy Logs** for the line:
```
Uvicorn running on http://0.0.0.0:<PORT>
```
Railway assigns its own `$PORT` value at runtime (commonly 8080), which may
differ from the `8000` default in the Dockerfile — always match whatever
the logs show, not the Dockerfile's `EXPOSE` value.

## Verify the Deployment

Once live, check these endpoints:
- `https://<your-app>.up.railway.app/health` — should return
  `{"status": "healthy", "ml_model": "loaded", "rag_pipeline": "loaded", ...}`
- `https://<your-app>.up.railway.app/docs` — interactive API explorer
- `https://<your-app>.up.railway.app/` — the dashboard

If `/health` shows `"ml_model": "unavailable"` or `"rag_pipeline":
"unavailable"`, check the Deploy Logs for `[WARN]` lines — these indicate
exactly which artifact failed to load (e.g. a missing `.pkl` file or
`datasets/manuals.json`).

