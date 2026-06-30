# Railway deployment

## Backend
1. Create a new Railway project.
2. Connect this repository.
3. Add a service for the backend.
4. Set the Start Command to:
   ```bash
   uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}
   ```
5. Deploy.

Your API will be available at:
- https://<your-railway-app>.up.railway.app/health
- https://<your-railway-app>.up.railway.app/docs

## Frontend
1. Create a second Railway service for the frontend.
2. Set the Root Directory to `frontend`.
3. Use a simple static hosting setup.
4. Set the environment variable:
   - `API_BASE=https://<your-backend-app>.up.railway.app`
5. Deploy.

The frontend page will call the backend using that API base.
