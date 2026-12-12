"""Structured SQL retrieval for multi-hop analytical invoice queries.

This module handles the "analytical mode" of the query planner:
  - Aggregation (sum of totals by vendor)
  - Comparison (which vendor had the highest tax)
  - Cross-document deduplication
  - Date-range filtering

It returns rows from SQLite and — critically — also loads supporting
chunk provenance so the UI can highlight source regions.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Query intent classifier
# ─────────────────────────────────────────────────────────────────────────────

_AGGREGATION_PATTERNS = re.compile(
    r"\b(total|sum|highest|lowest|maximum|minimum|most|least|average|avg|"
    r"how much|count|how many|compare|across|between|rank|top|bottom)\b",
    re.I,
)
_DATE_PATTERNS = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec"
    r"|\d{4}[-/]\d{1,2}|\d{1,2}/\d{4})\b",
    re.I,
)
_VENDOR_PATTERNS = re.compile(r"\b(vendor|supplier|from|seller|company)\b", re.I)
_DUPLICATE_PATTERNS = re.compile(r"\b(duplicate|duplication|fraud|same invoice|repeated)\b", re.I)


class QueryIntent:
    AGGREGATION = "aggregation"
    DUPLICATE = "duplicate"
    DOCUMENT_QA = "document_qa"


_SPECIFIC_ENTITY_PATTERNS = re.compile(
    r"\b(total|sum|tax|subtotal|gst|vat)\b.*\b(for|of|from|to|on|at|belonging to)\b",
    re.I
)


def classify_query(query: str, conn: sqlite3.Connection | None = None) -> str:
    """Return one of QueryIntent constants for the given natural-language query."""
    lower = query.lower()
    
    # Rule 1: If query refers to a specific invoice number, it's always document QA
    if re.search(r"\b(iv|inv|pinvs|sinsg|vs|tc)-\d+", lower):
        return QueryIntent.DOCUMENT_QA
        
    # Rule 2: If connection is provided, check for known invoice numbers or vendor names in the database
    if conn:
        try:
            # Check for exact invoice number match in the query (case insensitive)
            cursor = conn.execute("SELECT DISTINCT invoice_number FROM invoices WHERE invoice_number IS NOT NULL")
            inv_nums = [row[0].lower() for row in cursor.fetchall()]
            for num in inv_nums:
                if re.search(rf"\b{re.escape(num)}\b", lower):
                    return QueryIntent.DOCUMENT_QA
            
            # Check for exact or normalized vendor name match in the query
            cursor = conn.execute("SELECT DISTINCT vendor_name, vendor_name_normalized FROM invoices")
            vendors = set()
            for r in cursor.fetchall():
                if r[0]:
                    vendors.add(r[0].lower().strip())
                if r[1]:
                    vendors.add(r[1].lower().strip())
            
            for vendor in vendors:
                if vendor and vendor in lower:
                    # If it's a specific vendor query, route to document QA unless it contains aggregation keywords
                    if not any(w in lower for w in ("all", "across", "by", "per", "each", "every", "compare", "between")):
                        return QueryIntent.DOCUMENT_QA
        except Exception:
            pass

    # Rule 3: Check for duplicate intent
    if _DUPLICATE_PATTERNS.search(query):
        return QueryIntent.DUPLICATE
        
    # Rule 4: Check for aggregation intent, but prevent false positives for specific entity queries
    if _AGGREGATION_PATTERNS.search(query):
        # Queries specifying a target entity (e.g. "total amount for X") are routed to document QA,
        # unless they contain cross-document aggregation indicators.
        if _SPECIFIC_ENTITY_PATTERNS.search(lower):
            if not any(w in lower for w in ("all", "across", "by", "per", "each", "every", "compare", "between")):
                return QueryIntent.DOCUMENT_QA
        return QueryIntent.AGGREGATION
        
    return QueryIntent.DOCUMENT_QA


# ─────────────────────────────────────────────────────────────────────────────
# Parameter extraction from natural language
# ─────────────────────────────────────────────────────────────────────────────

_MONTH_MAP = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}

_CURRENCY_RE = re.compile(r"\b(SGD|USD|EUR|GBP|CNY|JPY|INR|RMB)\b", re.I)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def extract_date_range(query: str) -> tuple[str | None, str | None]:
    """Extract (date_from, date_to) strings in ISO format from a natural-language query."""
    year_match = _YEAR_RE.search(query)
    year = year_match.group(1) if year_match else None

    month_match = re.search("|".join(_MONTH_MAP.keys()), query, re.I)
    month = _MONTH_MAP[month_match.group(0).lower()] if month_match else None

    if year and month:
        # Single month
        date_from = f"{year}-{month}-01"
        # Last day approximation: just use end-of-month with 31 — SQLite will handle it
        next_month = str(int(month) % 12 + 1).zfill(2)
        next_year = str(int(year) + 1) if month == "12" else year
        date_to = f"{next_year}-{next_month}-01"
        return date_from, date_to
    if year:
        return f"{year}-01-01", f"{year}-12-31"
    return None, None


def extract_currency(query: str) -> str | None:
    match = _CURRENCY_RE.search(query)
    return match.group(1).upper() if match else None


def extract_metric(query: str) -> str:
    lower = query.lower()
    if "tax" in lower or "gst" in lower or "vat" in lower:
        return "tax"
    if "subtotal" in lower or "sub-total" in lower:
        return "subtotal"
    return "total"


# ─────────────────────────────────────────────────────────────────────────────
# Structured SQL retrieval
# ─────────────────────────────────────────────────────────────────────────────

def run_aggregation_query(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 20,
) -> dict[str, Any]:
    """Run a vendor-level aggregation and return rows + metadata."""
    from invoice_rag.db.store import aggregate_by_vendor

    metric = extract_metric(query)
    currency = extract_currency(query)
    date_from, date_to = extract_date_range(query)

    rows = aggregate_by_vendor(
        conn,
        metric=metric,
        currency=currency,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    return {
        "intent": QueryIntent.AGGREGATION,
        "metric": metric,
        "currency_filter": currency,
        "date_from": date_from,
        "date_to": date_to,
        "rows": rows,
        "row_count": len(rows),
    }


def run_duplicate_query(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return duplicate invoice groups."""
    from invoice_rag.db.store import find_duplicates

    groups = find_duplicates(conn)
    return {
        "intent": QueryIntent.DUPLICATE,
        "duplicate_groups": groups,
        "total_duplicates": sum(g["cnt"] - 1 for g in groups),
    }


def get_supporting_chunks(
    conn: sqlite3.Connection,
    document_ids: list[str],
    max_chunks: int = 5,
) -> list[dict[str, Any]]:
    """Load the highest-confidence summary chunks for a list of document IDs.

    These are returned alongside SQL results so the UI can highlight
    the source regions in the original PDF.
    """
    if not document_ids:
        return []
    placeholders = ",".join("?" * len(document_ids))
    rows = conn.execute(
        f"""
        SELECT * FROM chunks
        WHERE document_id IN ({placeholders})
          AND content_type = 'field'
        ORDER BY ocr_confidence DESC
        LIMIT ?
        """,
        document_ids + [max_chunks],
    ).fetchall()
    return [dict(r) for r in rows]
