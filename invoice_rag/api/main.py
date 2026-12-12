"""FastAPI application entry point.

Usage (dev):
    PYTHONPATH=/path/to/project_root uvicorn invoice_rag.api.main:app --reload --host 0.0.0.0 --port 8000

Usage (Tailscale production):
    PYTHONPATH=/path/to/project_root uvicorn invoice_rag.api.main:app --host 0.0.0.0 --port 8000
"""
from invoice_rag.api import create_app

app = create_app()
