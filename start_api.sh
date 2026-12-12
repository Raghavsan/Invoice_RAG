#!/usr/bin/env bash
# start_api.sh — Start the Invoice RAG FastAPI server
# Usage: ./start_api.sh [--port 8000] [--reload]
#
# This script sets up the environment and launches uvicorn.
# Run it from the project root (alltius_stuff/).
# Share via Tailscale by binding to 0.0.0.0.

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$PROJECT_ROOT/.venv2"
PORT="${PORT:-8000}"

# Check for reload flag
RELOAD_FLAG=""
for arg in "$@"; do
    if [[ "$arg" == "--reload" ]]; then
        RELOAD_FLAG="--reload"
    fi
    if [[ "$arg" == "--port" ]]; then
        shift
        PORT="$1"
    fi
done

echo "=== Invoice RAG API ==="
echo "Project root: $PROJECT_ROOT"
echo "Python env:   $VENV"
echo "Port:         $PORT"

# Detect Tailscale IP if available
TAILSCALE_IP=""
if command -v tailscale &>/dev/null; then
    TAILSCALE_IP=$(tailscale ip -4 2>/dev/null | head -1)
fi

echo ""
echo "UI will be available at:"
echo "  http://localhost:$PORT  (local)"
if [ -n "$TAILSCALE_IP" ]; then
    echo "  http://$TAILSCALE_IP:$PORT  (Tailscale)"
fi
echo ""

export PYTHONPATH="$PROJECT_ROOT"

"$VENV/bin/uvicorn" \
    invoice_rag.api.main:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    $RELOAD_FLAG
