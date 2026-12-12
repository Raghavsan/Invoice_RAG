"""Build field labels from the persisted OCR evaluation ingestion."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "invoice_rag_eval"
ALIASES = {"vendor_name": "vendor_legal_entity", "total_amount_before_vat": "total_amount_before_vat_gst", "total_amount": "total_amount_after_vat_gst"}
NUMERIC = {"subtotal", "tax", "total", "wht", "net_amount_after_wht", "total_amount_before_vat_gst", "vat_gst", "total_amount_after_vat_gst"}


def normalize(value: object, field: str) -> str:
    text = re.sub(r"<[^>]+>", "", str(value or "")).strip()
    if field in NUMERIC:
        try:
            from decimal import Decimal
            return str(Decimal(re.sub(r"[^0-9.-]", "", text)).normalize())
        except Exception:
            pass
    return "".join(re.findall(r"[\w]+", text.casefold()))


def main() -> None:
    conn = sqlite3.connect(DATA / "invoice_ocr.sqlite")
    conn.row_factory = sqlite3.Row
    docs = conn.execute("SELECT document_id, source_file FROM invoices").fetchall()
    output = []
    for doc in docs:
        filename = Path(doc["source_file"]).name
        gt_path = DATA / "ground_truth" / f"{Path(filename).stem}.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        preds = {r["field_name"]: r for r in conn.execute("SELECT field_name, field_value, confidence FROM extracted_fields WHERE document_id=?", (doc["document_id"],))}
        conf = conn.execute("SELECT AVG(ocr_confidence) FROM chunks WHERE document_id=? AND content_type!='field'", (doc["document_id"],)).fetchone()[0] or 0.0
        fields = []
        for item in gt.get("metadata", []):
            name = ALIASES.get(item["field"], item["field"])
            expected = str(item.get("value") or "")
            if not expected.strip():
                continue
            pred = preds.get(name)
            value = str(pred["field_value"] or "") if pred else ""
            numeric_or_id = name in NUMERIC or name in {"invoice_number", "invoice_date", "vendor_vat_id", "customer_vat_id"}
            fields.append({
                "field_name": name,
                "expected_value": expected,
                "prediction_value": value,
                "is_correct": int(normalize(value, name) == normalize(expected, name)),
                "ocr_confidence": float(conf),
                "fuzzy_match_score": float(pred["confidence"]) if pred else 0.0,
                "regex_format_valid": float(bool(value.strip()) and (bool(re.search(r"\d", value)) if numeric_or_id else True)),
                "document_id": Path(filename).stem,
            })
        output.append({"document_id": Path(filename).stem, "source_file": filename, "extraction_source": "persisted embedded-text with PaddleOCR fallback", "fields": fields})
    conn.close()
    destination = DATA / "ocr_ground_truth.json"
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    labeled = [row for invoice in output for row in invoice["fields"]]
    print(f"invoices={len(output)} fields={len(labeled)} correct={sum(row['is_correct'] for row in labeled)} wrote={destination}")


if __name__ == "__main__":
    main()
