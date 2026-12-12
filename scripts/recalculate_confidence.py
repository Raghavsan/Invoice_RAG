from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import PipelineConfig
from invoice_rag.db.models import get_connection
from invoice_rag.db.store import upsert_invoice, upsert_extracted_fields
from invoice_rag.schemas import InvoiceRecord, ExtractedField, BBox, LineItem
from invoice_rag.ingestion.extract import (
    field_confidences,
    calculate_calibrated_confidence,
    validate_date_format,
    validate_record,
    duplicate_fingerprint,
)
from invoice_rag.storage.duplicates import flag_duplicates
from invoice_rag.utils import read_json, write_json


def load_record_from_json(path: Path) -> InvoiceRecord:
    data = read_json(path, {})
    record = InvoiceRecord(
        document_id=data["document_id"],
        source_file=data["source_file"],
    )
    for key in [
        "is_invoice",
        "invoice_number",
        "invoice_date",
        "due_date",
        "vendor_name",
        "vendor_name_normalized",
        "customer_name",
        "customer_name_normalized",
        "currency_raw",
        "currency_normalized",
        "subtotal",
        "tax",
        "total",
        "payment_terms",
        "po_number",
        "vendor_address",
        "vendor_vat_id",
        "customer_address",
        "customer_vat_id",
        "wht",
        "net_amount_after_wht",
        "vendor_bank_name",
        "vendor_bank_account_name",
        "vendor_bank_account_number",
        "vendor_bank_swift",
        "description",
        "duplicate_of",
    ]:
        if key in data:
            setattr(record, key, data[key])

    # Deserialize extracted_fields
    record.extracted_fields = {}
    for name, ef_dict in data.get("extracted_fields", {}).items():
        bbox = None
        if ef_dict.get("bbox_image_px"):
            b = ef_dict["bbox_image_px"]
            bbox = BBox(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"])
        record.extracted_fields[name] = ExtractedField(
            field_name=ef_dict["field_name"],
            value=ef_dict["value"],
            page_number=ef_dict.get("page_number"),
            bbox_image_px=bbox,
        )

    # Deserialize line_items
    record.line_items = []
    for li_dict in data.get("line_items", []):
        bbox = None
        if li_dict.get("bbox_image_px"):
            b = li_dict["bbox_image_px"]
            bbox = BBox(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"])
        record.line_items.append(
            LineItem(
                description=li_dict.get("description", ""),
                quantity=li_dict.get("quantity"),
                unit_price=li_dict.get("unit_price"),
                amount=li_dict.get("amount"),
                currency_raw=li_dict.get("currency_raw", ""),
                currency_normalized=li_dict.get("currency_normalized", ""),
                confidence=li_dict.get("confidence", 0.0),
                item_code=li_dict.get("item_code", ""),
                unit_of_measurement=li_dict.get("unit_of_measurement", ""),
                page_number=li_dict.get("page_number"),
                bbox_image_px=bbox,
            )
        )

    record.validation_warnings = data.get("validation_warnings", [])
    record.field_confidence = data.get("field_confidence", {})
    record.duplicate_fingerprint = data.get("duplicate_fingerprint", "")
    record.parse_confidence = data.get("parse_confidence", 0.0)
    return record


def main() -> None:
    config = PipelineConfig()
    parsed_dir = config.parsed_dir
    db_path = config.work_dir / "invoices.db"

    print(f"Recalculating confidence in {parsed_dir}...")

    # 1. Update each individual JSON file with the new confidence and date checks
    record_paths = sorted(parsed_dir.glob("*/invoice_record.json"))
    for path in record_paths:
        record = load_record_from_json(path)

        # Clear invalid dates before mapping fields
        if record.invoice_date and not validate_date_format(record.invoice_date):
            record.invoice_date = ""
        if record.due_date and not validate_date_format(record.due_date):
            record.due_date = ""

        # Rebuild extracted_fields dict after cleaning dates
        if "invoice_date" in record.extracted_fields and not record.invoice_date:
            record.extracted_fields.pop("invoice_date", None)
        if "due_date" in record.extracted_fields and not record.due_date:
            record.extracted_fields.pop("due_date", None)

        record.field_confidence = field_confidences(record)
        record.validation_warnings = []
        validate_record(record)
        record.duplicate_fingerprint = duplicate_fingerprint(record)
        record.parse_confidence = calculate_calibrated_confidence(record)

        # Save back to JSON
        from dataclasses import asdict

        write_json(path, asdict(record))

    # 2. Run duplicate flagging (updates duplicate_of in JSON files)
    print("Flagging duplicates...")
    flag_duplicates(parsed_dir)

    # 3. Read the updated JSON files and update the SQLite database
    print(f"Syncing SQLite database at {db_path}...")
    conn = get_connection(db_path)

    # Re-read and upsert
    for path in record_paths:
        record = load_record_from_json(path)

        # Load ocr_pages.json to find page count
        ocr_path = path.parent / "ocr_pages.json"
        ocr_data = read_json(ocr_path, [])
        page_count = len(ocr_data)

        with conn:
            upsert_invoice(conn, record, page_count=page_count)
            upsert_extracted_fields(conn, record)

    conn.close()
    print("Recalculation and DB sync complete!")


if __name__ == "__main__":
    main()
