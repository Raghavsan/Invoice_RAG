"""Run lightweight embedded-text extraction and compare its fields to ZALORA GT."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from invoice_rag.ingestion.extract import extract_invoice_record
from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline
from invoice_rag.schemas import OCRPage, PageGeometry, RenderedPage

GT_TO_PRED = {
    "vendor_name": "vendor_legal_entity",
    "customer_legal_entity": "customer_legal_entity",
    "total_amount_before_vat": "total_amount_before_vat_gst",
    "total_amount": "total_amount_after_vat_gst",
}
PRED_FIELDS = {
    "invoice_number", "invoice_date", "payment_terms", "due_date", "vendor_legal_entity",
    "vendor_address", "vendor_vat_id", "customer_legal_entity", "customer_address",
    "customer_vat_id", "currency", "total_amount_before_vat_gst", "vat_gst",
    "total_amount_after_vat_gst", "wht", "net_amount_after_wht", "description",
    "vendor_bank_name", "vendor_bank_account_name", "vendor_bank_account_number", "vendor_bank_swift",
}
NUMERIC_FIELDS = {"subtotal", "tax", "total", "wht", "net_amount_after_wht", "total_amount_before_vat_gst", "vat_gst", "total_amount_after_vat_gst"}


def normalize(value: object, field_name: str) -> str:
    text = re.sub(r"<[^>]+>", "", str(value or "")).strip()
    if field_name in NUMERIC_FIELDS:
        try:
            from decimal import Decimal
            return str(Decimal(re.sub(r"[^0-9.-]", "", text)).normalize())
        except Exception:
            pass
    return "".join(re.findall(r"[\w]+", text.casefold()))


def expected_values(record: dict) -> dict[str, str]:
    return {GT_TO_PRED.get(item["field"], item["field"]): str(item.get("value") or "") for item in record.get("metadata", [])}


def main() -> None:
    from invoice_rag.utils import stable_id

    data_dir = ROOT / "data" / "invoice_rag_eval"
    ocr = OCRPipeline(OCRConfig(use_surya=False, use_paddle=False, use_embedded_text=True))
    output = []
    for pdf_path in sorted((data_dir / "documents").glob("*.pdf")):
        gt_path = data_dir / "ground_truth" / f"{pdf_path.stem}.json"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing paired annotation for {pdf_path.name}")
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        doc_id = stable_id(str(pdf_path.resolve()), prefix="eval_")
        pages = []
        with fitz.open(pdf_path) as document:
            for index, page in enumerate(document, 1):
                rect = page.rect
                dpi = 150
                rendered = RenderedPage(
                    document_id=doc_id,
                    source_file=str(pdf_path),
                    page_number=index,
                    image_path="",
                    geometry=PageGeometry(index, rect.width, rect.height, round(rect.width * dpi / 72), round(rect.height * dpi / 72), dpi),
                    embedded_text=page.get_text("text") or "",
                )
                pages.append(ocr.parse_page(rendered))
        record = extract_invoice_record(doc_id, str(pdf_path), pages)
        predictions = {name: field.value for name, field in record.extracted_fields.items()}
        expected = expected_values(gt)
        rows = []
        mean_ocr = sum(page.mean_confidence for page in pages) / max(len(pages), 1)
        for field_name, expected_value in expected.items():
            if field_name not in PRED_FIELDS or not expected_value.strip():
                continue
            prediction = predictions.get(field_name, "")
            field = record.extracted_fields.get(field_name)
            fuzzy = field.confidence if field else 0.0
            format_valid = float(bool(prediction.strip()) and (bool(re.search(r"\d", prediction)) if field_name in {"invoice_number", "invoice_date", "vendor_vat_id", "customer_vat_id", *NUMERIC_FIELDS} else True))
            rows.append({
                "field_name": field_name,
                "expected_value": expected_value,
                "prediction_value": prediction,
                "is_correct": int(normalize(prediction, field_name) == normalize(expected_value, field_name)),
                "ocr_confidence": mean_ocr,
                "fuzzy_match_score": fuzzy,
                "regex_format_valid": format_valid,
                "document_id": pdf_path.stem,
            })
        output.append({"document_id": pdf_path.stem, "source_file": pdf_path.name, "extraction_source": "embedded_pdf_text_only", "has_embedded_text": any(page.text for page in pages), "fields": rows})

    destination = data_dir / "ground_truth.json"
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = [row for invoice in output for row in invoice["fields"]]
    print(f"invoices={len(output)} labeled_fields={len(fields)} exact_correct={sum(r['is_correct'] for r in fields)}")
    print(f"invoices_with_embedded_text={sum(item['has_embedded_text'] for item in output)} of {len(output)}")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
