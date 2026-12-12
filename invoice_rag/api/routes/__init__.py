"""Routes package — re-export all routers for easy registration."""
from invoice_rag.api.routes import chunks, documents, health, ingest, search

__all__ = ["chunks", "documents", "health", "ingest", "search"]
