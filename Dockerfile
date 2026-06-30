FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential gcc g++ libgomp1 git && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure frontend/static directory exists (required by StaticFiles mount)
RUN mkdir -p frontend/static

EXPOSE 8000
CMD uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}
