#!/usr/bin/env bash
# Start Qdrant in Docker and run the FastAPI backend directly on the host.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QDRANT_CONTAINER="qdrant-server"

echo "=== Starting Qdrant container ==="
if docker container inspect "$QDRANT_CONTAINER" >/dev/null 2>&1; then
  docker start "$QDRANT_CONTAINER" >/dev/null
else
  docker run -d \
    --name "$QDRANT_CONTAINER" \
    --restart unless-stopped \
    -p 6333:6333 \
    -p 6334:6334 \
    -v qdrant_storage:/qdrant/storage \
    qdrant/qdrant:latest >/dev/null
fi

echo "=== Starting FastAPI backend on http://localhost:8001 ==="
export QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
export PYTHONPATH="$PROJECT_DIR/backend/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT_DIR/backend"
exec uv run uvicorn api.server:app --host 0.0.0.0 --port 8001
