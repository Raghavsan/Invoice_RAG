"""SQLite schema creation and connection helpers.

Tables
------
invoices        — one row per parsed document (structured fields, provenance)
line_items      — one row per line-item within an invoice
chunks          — mirrors the vector store; stores full bbox provenance for UI
entity_mentions — lightweight entity index (vendor, customer, invoice_number) for multi-hop

Design notes
------------
- Uses standard library sqlite3 only — no ORM, no extra dependency.
- Duplicate invoices are NOT dropped: duplicate_fingerprint column is populated
  and a unique index on it will cause a UNIQUE conflict; callers should use
  INSERT OR IGNORE or INSERT OR REPLACE as appropriate.
- Every record stores the original source_file path so the API can serve
  the raw PDF to the UI without a separate lookup.
- bbox columns are stored as JSON text so the UI layer can deserialise them
  without needing a spatial extension.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path


_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS invoices (
    document_id               TEXT PRIMARY KEY,
    source_file               TEXT NOT NULL,
    is_invoice                INTEGER NOT NULL DEFAULT 0,
    invoice_number            TEXT,
    invoice_date              TEXT,
    due_date                  TEXT,
    vendor_name               TEXT,
    vendor_name_normalized    TEXT,
    customer_name             TEXT,
    customer_name_normalized  TEXT,
    currency_raw              TEXT,
    currency_normalized       TEXT,
    subtotal                  REAL,
    tax                       REAL,
    total                     REAL,
    payment_terms             TEXT,
    po_number                 TEXT,
    
    -- Additional required fields
    vendor_address            TEXT,
    vendor_vat_id             TEXT,
    customer_address          TEXT,
    customer_vat_id          TEXT,
    wht                       REAL,
    net_amount_after_wht      REAL,
    vendor_bank_name          TEXT,
    vendor_bank_account_name  TEXT,
    vendor_bank_account_number TEXT,
    vendor_bank_swift         TEXT,

    parse_confidence          REAL,
    duplicate_fingerprint     TEXT,
    duplicate_of              TEXT,
    validation_warnings       TEXT,   -- JSON array
    field_confidence          TEXT,   -- JSON object
    page_count                INTEGER,
    ingested_at               TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_invoices_vendor   ON invoices(vendor_name_normalized);
CREATE INDEX IF NOT EXISTS idx_invoices_customer ON invoices(customer_name_normalized);
CREATE INDEX IF NOT EXISTS idx_invoices_date     ON invoices(invoice_date);
CREATE INDEX IF NOT EXISTS idx_invoices_total    ON invoices(total);
CREATE INDEX IF NOT EXISTS idx_invoices_dupfp    ON invoices(duplicate_fingerprint);

CREATE TABLE IF NOT EXISTS line_items (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id         TEXT NOT NULL REFERENCES invoices(document_id) ON DELETE CASCADE,
    description         TEXT,
    quantity            REAL,
    unit_price          REAL,
    amount              REAL,
    currency_raw        TEXT,
    currency_norm       TEXT,
    confidence          REAL,
    sort_order          INTEGER,
    item_code           TEXT,
    unit_of_measurement TEXT,
    page_number         INTEGER,
    bbox_x0             REAL,
    bbox_y0             REAL,
    bbox_x1             REAL,
    bbox_y1             REAL
);

CREATE INDEX IF NOT EXISTS idx_line_items_doc ON line_items(document_id);

CREATE TABLE IF NOT EXISTS extracted_fields (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id      TEXT NOT NULL REFERENCES invoices(document_id) ON DELETE CASCADE,
    field_name       TEXT NOT NULL,
    field_value      TEXT,
    page_number      INTEGER,
    confidence       REAL NOT NULL DEFAULT 0,
    bbox_x0          REAL,
    bbox_y0          REAL,
    bbox_x1          REAL,
    bbox_y1          REAL
);

CREATE INDEX IF NOT EXISTS idx_extracted_fields_doc ON extracted_fields(document_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id            TEXT PRIMARY KEY,
    document_id         TEXT NOT NULL REFERENCES invoices(document_id) ON DELETE CASCADE,
    source_file         TEXT NOT NULL,
    page_number         INTEGER,
    content             TEXT,
    content_type        TEXT,
    ocr_confidence      REAL,
    language_hints      TEXT,   -- comma-separated
    -- UI provenance (all bbox values in image pixel space)
    bbox_x0             REAL,
    bbox_y0             REAL,
    bbox_x1             REAL,
    bbox_y1             REAL,
    page_image_width_px  INTEGER,
    page_image_height_px INTEGER,
    page_width_pts      REAL,
    page_height_pts     REAL,
    dpi                 INTEGER,
    -- extended metadata as JSON for forward-compatibility
    metadata_json       TEXT
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc  ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(document_id, page_number);

CREATE TABLE IF NOT EXISTS entity_mentions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id  TEXT NOT NULL REFERENCES invoices(document_id) ON DELETE CASCADE,
    entity_type  TEXT NOT NULL,  -- 'vendor' | 'customer' | 'invoice_number' | 'currency' | 'product'
    entity_value TEXT NOT NULL,
    norm_value   TEXT,
    chunk_id     TEXT
);

CREATE INDEX IF NOT EXISTS idx_entity_doc   ON entity_mentions(document_id);
CREATE INDEX IF NOT EXISTS idx_entity_type  ON entity_mentions(entity_type, norm_value);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Return a WAL-mode connection; create the schema if the file is new."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(extracted_fields)")}
    if "confidence" not in columns:
        conn.execute("ALTER TABLE extracted_fields ADD COLUMN confidence REAL NOT NULL DEFAULT 0")
    conn.commit()
    return conn


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)
