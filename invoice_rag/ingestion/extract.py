from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rapidfuzz.fuzz import partial_ratio

from invoice_rag.currency import detect_currency_raw, normalize_currency
from invoice_rag.schemas import BBox, ExtractedField, InvoiceRecord, LineItem, OCRPage
from invoice_rag.utils import normalize_name, stable_id


# Simple heuristics for regex fallback
INVOICE_TITLE_RE = re.compile(
    r"\b(tax\s+invoice|gst\s+invoice|vat\s+invoice|commercial\s+invoice|sales\s+invoice|invoice|bill)\b",
    re.I,
)
# Enforce same-line delimiter matching using [ \t]*
INVOICE_NO_RE = re.compile(
    r"(?:invoice\s*(?:no\.?|number|#)?|inv(?:oice)?\.?\s*#?)[ \t]*[:\- \t]*([A-Z0-9][A-Z0-9\-_/]{2,})",
    re.I,
)
INVOICE_ID_RE = re.compile(
    r"\b(?:IV-\d{3,}|INV[-_\s]?\d{3,}|PINVS\d{3,}|SINSG\d{3,}|VS\d{3,}|A\d{4,}|TC-\d{3,})\b",
    re.I,
)
# Match strict date boundaries and exclude arbitrary words
DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}"
    r"|\d{1,2}[/\-\s]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[/\-\s]+\d{2,4}"
    r")\b",
    re.I
)
TOTAL_RE = re.compile(
    r"\b(?:grand\s+total|total\s+(?:sgd\s+)?(?:incl\.?\s+gst)?|net\s+amount|amount\s+due|balance\s+due)\D{0,30}([0-9][0-9,]*\.\d{2})",
    re.I,
)
GST_RE = re.compile(r"\b(?:gst|tax|vat)\D{0,20}([0-9][0-9,]*\.\d{2})", re.I)
PO_RE = re.compile(
    r"\b(?:p\.?o\.?\s*(?:no|num|#)?|purchase\s+order)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-_/]{2,})",
    re.I,
)


def extract_invoice_record(
    document_id: str,
    source_file: str,
    pages: list[OCRPage],
    vlm_client: Any | None = None,
) -> InvoiceRecord:
    text = "\n".join(page.text for page in pages)
    record = InvoiceRecord(document_id=document_id, source_file=source_file)
    record.is_invoice = bool(INVOICE_TITLE_RE.search(text))

    vlm_data: dict[str, Any] = {}
    if vlm_client:
        # Run VLM directly for all files if client is available
        first_page_img = pages[0].rendered_page.image_path if pages else ""
        if first_page_img:
            vlm_data = vlm_client.extract_invoice_fields(first_page_img)

    # Heuristic extraction
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    record.invoice_number = extract_invoice_number(lines, text)
    record.invoice_date = extract_date_with_anchor(text, ["invoice date", "date of issue", "inv date", "date"])
    record.due_date = extract_date_with_anchor(text, ["due date", "payment due", "due by", "pay before"])
    record.po_number = first_match(PO_RE, text)
    record.currency_raw = detect_currency_raw(text)
    record.currency_normalized = normalize_currency(record.currency_raw, text)
    record.total = extract_total(lines, text)
    record.tax = parse_amount(first_match(GST_RE, text))
    record.subtotal = (
        (record.total - record.tax)
        if (record.total is not None and record.tax is not None)
        else record.total
    )

    # Layout-aware party guessing (no hardcoding)
    v_name, c_name = identify_parties_by_layout(pages)
    record.vendor_name = v_name
    record.customer_name = c_name
    record.vendor_name_normalized = normalize_name(record.vendor_name)
    record.customer_name_normalized = normalize_name(record.customer_name)

    # Merge in VLM data if extracted successfully
    if vlm_data:
        record.po_number = vlm_data.get("po_number") or record.po_number
        record.invoice_number = vlm_data.get("invoice_number") or record.invoice_number
        record.invoice_date = vlm_data.get("invoice_date") or record.invoice_date
        record.payment_terms = vlm_data.get("payment_terms") or record.payment_terms
        record.due_date = vlm_data.get("due_date") or record.due_date
        record.vendor_name = vlm_data.get("vendor_legal_entity") or record.vendor_name
        record.vendor_address = vlm_data.get("vendor_address") or record.vendor_address
        record.vendor_vat_id = vlm_data.get("vendor_vat_id") or record.vendor_vat_id
        record.customer_name = vlm_data.get("customer_legal_entity") or record.customer_name
        record.customer_address = vlm_data.get("customer_address") or record.customer_address
        record.customer_vat_id = vlm_data.get("customer_vat_id") or record.customer_vat_id
        record.description = vlm_data.get("description") or record.description
        record.currency_normalized = vlm_data.get("currency") or record.currency_normalized
        record.subtotal = (
            parse_amount_val(vlm_data.get("total_amount_before_vat_gst")) or record.subtotal
        )
        record.tax = parse_amount_val(vlm_data.get("vat_gst")) or record.tax
        record.total = parse_amount_val(vlm_data.get("total_amount_after_vat_gst")) or record.total
        record.wht = parse_amount_val(vlm_data.get("wht"))
        record.net_amount_after_wht = parse_amount_val(vlm_data.get("net_amount_after_wht"))
        record.vendor_bank_name = vlm_data.get("vendor_bank_name") or ""
        record.vendor_bank_account_name = vlm_data.get("vendor_bank_account_name") or ""
        record.vendor_bank_account_number = vlm_data.get("vendor_bank_account_number") or ""
        record.vendor_bank_swift = vlm_data.get("vendor_bank_swift") or ""

        # Normalize names again
        record.vendor_name_normalized = normalize_name(record.vendor_name)
        record.customer_name_normalized = normalize_name(record.customer_name)

        # Parse line items from VLM
        record.line_items = []
        for index, item in enumerate(vlm_data.get("line_items") or []):
            desc = item.get("item_description") or ""
            qty = parse_amount_val(item.get("quantity"))
            price = parse_amount_val(item.get("unit_price"))
            amt = parse_amount_val(item.get("total_price_before_vat")) or (
                (qty * price) if (qty is not None and price is not None) else None
            )
            li = LineItem(
                description=desc,
                quantity=qty,
                unit_price=price,
                amount=amt,
                item_code=item.get("item_code") or "",
                unit_of_measurement=item.get("unit_of_measurement") or "",
            )
            # Find line item provenance coords
            li.page_number, li.bbox_image_px = find_provenance_for_text(desc, pages)
            record.line_items.append(li)

    # If line_items are empty but heuristics have lines, we can keep them
    if not record.line_items:
        # Fallback line items
        for index, line in enumerate(lines[:10]):
            if re.search(r"\d", line) and len(line) > 10:
                li = LineItem(description=line, confidence=0.50)
                li.page_number, li.bbox_image_px = find_provenance_for_text(line, pages)
                record.line_items.append(li)

    # Clear invalid dates before mapping fields
    if record.invoice_date and not validate_date_format(record.invoice_date):
        record.invoice_date = ""
    if record.due_date and not validate_date_format(record.due_date):
        record.due_date = ""

    # Populate coordinates mapping for all 22 required fields
    fields_map = {
        "po_number": record.po_number,
        "invoice_number": record.invoice_number,
        "invoice_date": record.invoice_date,
        "payment_terms": record.payment_terms,
        "due_date": record.due_date,
        "vendor_legal_entity": record.vendor_name,
        "vendor_address": record.vendor_address,
        "vendor_vat_id": record.vendor_vat_id,
        "customer_legal_entity": record.customer_name,
        "customer_address": record.customer_address,
        "customer_vat_id": record.customer_vat_id,
        "description": record.description,
        "currency": record.currency_normalized or record.currency_raw,
        "total_amount_before_vat_gst": str(record.subtotal) if record.subtotal is not None else "",
        "vat_gst": str(record.tax) if record.tax is not None else "",
        "total_amount_after_vat_gst": str(record.total) if record.total is not None else "",
        "wht": str(record.wht) if record.wht is not None else "",
        "net_amount_after_wht": str(record.net_amount_after_wht)
        if record.net_amount_after_wht is not None
        else "",
        "vendor_bank_name": record.vendor_bank_name,
        "vendor_bank_account_name": record.vendor_bank_account_name,
        "vendor_bank_account_number": record.vendor_bank_account_number,
        "vendor_bank_swift": record.vendor_bank_swift,
    }

    record.extracted_fields = {}
    for name, val in fields_map.items():
        if val:
            p_num, bbox, match_confidence = find_provenance_match(val, pages)
            record.extracted_fields[name] = ExtractedField(
                field_name=name,
                value=val,
                page_number=p_num,
                bbox_image_px=bbox,
                confidence=match_confidence,
            )

    record.field_confidence = field_confidences(record)
    confidence_aliases = {
        "vendor_legal_entity": "vendor_name",
        "customer_legal_entity": "customer_name",
        "currency": "currency",
        "total_amount_before_vat_gst": "subtotal",
        "total_amount_after_vat_gst": "total",
        "vat_gst": "tax",
    }
    for field_name, field in record.extracted_fields.items():
        confidence_key = confidence_aliases.get(field_name, field_name)
        if field.confidence > 0:
            record.field_confidence[confidence_key] = field.confidence
    validate_record(record)
    record.duplicate_fingerprint = duplicate_fingerprint(record)
    record.parse_confidence = calculate_calibrated_confidence(record)
    return record


def fuzzy_span_match(val_clean: str, span_text: str, threshold: float = 0.82) -> bool:
    """Return whether normalized text is present or a close OCR match."""
    needle = normalize_for_match(val_clean)
    haystack = normalize_for_match(span_text)
    if not needle or not haystack:
        return False
    if len(needle) <= 3:
        return needle == haystack or needle in haystack
    return best_substring_similarity(needle, haystack) >= threshold or best_substring_similarity(
        _ocr_zero_normalize(needle), _ocr_zero_normalize(haystack)
    ) >= threshold


def find_provenance_for_text(val: str, pages: list[OCRPage]) -> tuple[int | None, BBox | None]:
    """Compatibility wrapper returning the best coordinate match."""
    page_number, bbox, _ = find_provenance_match(val, pages)
    return page_number, bbox


def find_provenance_match(
    val: str,
    pages: list[OCRPage],
) -> tuple[int | None, BBox | None, float]:
    """Match extracted text to the best spatially connected OCR span group."""
    if not val or not val.strip():
        return None, None, 0.0
    target = normalize_for_match(val)
    if not target:
        return None, None, 0.0

    best: tuple[float, int, BBox] | None = None
    for page in pages:
        p_num = page.rendered_page.page_number
        spans = sorted(page.spans, key=lambda s: (s.bbox_image_px.y0, s.bbox_image_px.x0))
        groups: list[list] = [[span] for span in spans]
        for index, span in enumerate(spans):
            group = [span]
            for next_span in spans[index + 1:index + 9]:
                if spatially_adjacent(group[-1], next_span):
                    group.append(next_span)
                    groups.append(group.copy())
                elif next_span.bbox_image_px.y0 - group[-1].bbox_image_px.y1 > max(
                    span.bbox_image_px.y1 - span.bbox_image_px.y0, 1
                ) * 1.8:
                    break

        for group in groups:
            candidate_text = " ".join(span.text for span in group)
            candidate = normalize_for_match(candidate_text)
            if not candidate:
                continue
            similarity = 1.0 if target in candidate else best_substring_similarity(target, candidate)
            similarity = max(
                similarity,
                1.0 if _ocr_zero_normalize(target) in _ocr_zero_normalize(candidate) else best_substring_similarity(
                    _ocr_zero_normalize(target), _ocr_zero_normalize(candidate)
                ),
            )
            if len(target) <= 3 and target not in candidate:
                similarity = 0.0
            if similarity < 0.58:
                continue
            bbox = BBox(
                min(s.bbox_image_px.x0 for s in group),
                min(s.bbox_image_px.y0 for s in group),
                max(s.bbox_image_px.x1 for s in group),
                max(s.bbox_image_px.y1 for s in group),
            )
            confidence = similarity * sum(s.confidence for s in group) / len(group)
            if best is None or confidence > best[0]:
                best = (confidence, p_num, bbox)

    if best is None:
        return None, None, 0.0
    return best[1], best[2], round(best[0], 4)


def normalize_for_match(text: str) -> str:
    return "".join(re.findall(r"[\w]+", (text or "").casefold(), flags=re.UNICODE))


def best_substring_similarity(target: str, candidate: str) -> float:
    if not target or not candidate:
        return 0.0
    if target in candidate:
        return 1.0
    if len(target) <= 3:
        return 0.0
    if len(candidate) < len(target) * 0.6:
        return 0.0
    return partial_ratio(target, candidate) / 100.0


def _ocr_zero_normalize(text: str) -> str:
    if any(char.isdigit() for char in text) and any(char.isalpha() for char in text):
        return text.replace("o", "0")
    return text


def spatially_adjacent(left: Any, right: Any) -> bool:
    a, b = left.bbox_image_px, right.bbox_image_px
    ah = max(a.y1 - a.y0, 1.0)
    bh = max(b.y1 - b.y0, 1.0)
    vertical_overlap = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    same_line = vertical_overlap / min(ah, bh) >= 0.35
    horizontal_gap = max(0.0, b.x0 - a.x1)
    close_on_line = same_line and horizontal_gap <= max(ah, bh) * 3.0
    vertical_gap = max(0.0, b.y0 - a.y1)
    next_line = vertical_gap <= max(ah, bh) * 1.35 and abs(a.x0 - b.x0) <= max(ah, bh) * 5.0
    return close_on_line or next_line


def first_match(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text or "")
    return match.group(1).strip() if match else ""


def parse_amount(value: str) -> float | None:
    if not value:
        return None
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def parse_amount_val(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    # Parse string representation
    cleaned = re.sub(r"[^\d.-]", "", str(value))
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_invoice_number(lines: list[str], text: str) -> str:
    for line in lines:
        match = INVOICE_ID_RE.search(line)
        if match:
            return match.group(0).strip(" .:")
    direct = first_match(INVOICE_NO_RE, text)
    if direct.upper() not in {"BILL", "SHIP", "TO", "TEL", "NO", "DATE"}:
        return direct
    for index, line in enumerate(lines):
        if re.search(r"invoice\s+no", line, re.I):
            for candidate in lines[index + 1 : index + 8]:
                candidate = candidate.strip(" .:")
                if candidate.upper() in {"BILL", "SHIP", "TO", "TEL", "NO", "DATE"}:
                    continue
                if re.search(r"\d", candidate) and len(candidate) >= 3:
                    return candidate
    return ""


def extract_total(lines: list[str], text: str) -> float | None:
    direct = parse_amount(first_match(TOTAL_RE, text))
    candidates: list[float] = []
    for index, line in enumerate(lines):
        if re.search(r"\b(total|balance\s+due|amount\s+due)\b", line, re.I) and not re.search(
            r"\b(sub\s*total|gst|tax)\b", line, re.I
        ):
            window = " ".join(lines[index : index + 4])
            candidates.extend(parse_all_amounts(window))
    if candidates:
        return max(candidates)
    return direct


def parse_all_amounts(text: str) -> list[float]:
    values = []
    for match in re.finditer(r"\b[0-9][0-9,]*\.\d{2}\b", text or ""):
        amount = parse_amount(match.group(0))
        if amount is not None:
            values.append(amount)
    return values


def validate_date_format(val: str) -> bool:
    """Verify that a string represents a valid date (not gibberish like '78 pcs 20')."""
    if not val or not val.strip():
        return False
    clean = val.strip()
    months_pattern = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
    valid_patterns = [
        # YYYY-MM-DD or YYYY/MM/DD
        r"^\d{4}[/\-]\d{2}[/\-]\d{2}$",
        # DD-MM-YYYY or DD/MM/YYYY or DD-MM-YY or DD/MM/YY
        r"^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}$",
        # DD Month YYYY or DD Month YY (e.g. 22 Oct 2025)
        r"^\d{1,2}[/\-\s]+" + months_pattern + r"[/\-\s]+\d{2,4}$",
        # Month DD, YYYY or Month DD YYYY (e.g. October 22, 2025)
        r"^" + months_pattern + r"[/\-\s]+\d{1,2},?[/\-\s]+\d{2,4}$",
    ]
    return any(re.match(p, clean, re.I) for p in valid_patterns)


def extract_date_with_anchor(text: str, anchors: list[str]) -> str:
    """Find a date format that is physically close/associated with anchor keywords."""
    lines = text.splitlines()
    date_pattern = r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{1,2}[/\-\s]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[/\-\s]+\d{2,4})\b"
    for index, line in enumerate(lines):
        if any(re.search(rf"\b{re.escape(anchor)}\b", line, re.I) for anchor in anchors):
            # Look on the same line first
            match = re.search(date_pattern, line, re.I)
            if match:
                return match.group(0)
            # Look on the next 2 lines
            for next_line in lines[index + 1 : index + 3]:
                match = re.search(date_pattern, next_line, re.I)
                if match:
                    return match.group(0)
    return ""


def identify_parties_by_layout(pages: list[OCRPage]) -> tuple[str, str]:
    """Identify Vendor and Customer names by analyzing page layout zones without hardcoding."""
    if not pages:
        return "", ""
    
    # Concatenate all lines in reading order
    lines = [s.text.strip() for s in pages[0].spans if s.text.strip()]
    
    # Find the Bill-To/Customer boundary
    bill_to_idx = -1
    for i, line in enumerate(lines):
        if re.search(r"\b(bill\s+to|invoice\s+to|sold\s+to|customer|deliver\s+to)\b", line, re.I):
            bill_to_idx = i
            break
            
    vendor_name = ""
    customer_name = ""
    
    # If a Bill-To anchor is found, the company name immediately following it is the Customer
    if bill_to_idx != -1:
        for candidate in lines[bill_to_idx + 1 : bill_to_idx + 6]:
            if re.search(r"\b(pte|ltd|co|inc|corp|limited)\b", candidate, re.I):
                customer_name = candidate
                break
        if not customer_name and bill_to_idx + 1 < len(lines):
            customer_name = lines[bill_to_idx + 1]
            
    # The Vendor is a company name near the top of the page (excluding the Customer zone)
    for line in lines:
        if line == customer_name:
            continue
        if re.search(r"\b(pte|ltd|co|inc|corp|limited)\b", line, re.I):
            # Exclude lines that are part of other fields or common signatures/footers
            if not re.search(r"\b(received|delivered|attention|payable|sign|chop|subject|terms|conditions|standard\s+chartered)\b", line, re.I):
                vendor_name = line
                break
                
    return vendor_name, customer_name


def field_confidences(record: InvoiceRecord) -> dict[str, float]:
    return {
        "is_invoice": 0.95 if record.is_invoice else 0.10,
        "invoice_number": 0.90 if record.invoice_number else 0.0,
        "invoice_date": 0.85 if (record.invoice_date and validate_date_format(record.invoice_date)) else 0.0,
        "vendor_name": 0.70 if record.vendor_name else 0.0,
        "customer_name": 0.70 if record.customer_name else 0.0,
        "total": 0.85 if record.total is not None else 0.0,
        "currency": 0.75 if record.currency_normalized else 0.0,
        "po_number": 0.50 if record.po_number else 0.0,
        "payment_terms": 0.50 if record.payment_terms else 0.0,
        "due_date": 0.70 if (record.due_date and validate_date_format(record.due_date)) else 0.0,
        "vendor_address": 0.60 if record.vendor_address else 0.0,
        "vendor_vat_id": 0.60 if record.vendor_vat_id else 0.0,
        "customer_address": 0.60 if record.customer_address else 0.0,
        "customer_vat_id": 0.60 if record.customer_vat_id else 0.0,
        "description": 0.50 if record.description else 0.0,
        "total_amount_before_vat_gst": 0.70 if record.subtotal is not None else 0.0,
        "vat_gst": 0.70 if record.tax is not None else 0.0,
        "total_amount_after_vat_gst": 0.85 if record.total is not None else 0.0,
        "wht": 0.50 if record.wht is not None else 0.0,
        "net_amount_after_wht": 0.60 if record.net_amount_after_wht is not None else 0.0,
        "vendor_bank_name": 0.60 if record.vendor_bank_name else 0.0,
        "vendor_bank_account_name": 0.60 if record.vendor_bank_account_name else 0.0,
        "vendor_bank_account_number": 0.60 if record.vendor_bank_account_number else 0.0,
        "vendor_bank_swift": 0.60 if record.vendor_bank_swift else 0.0,
    }


def calculate_calibrated_confidence(record: InvoiceRecord) -> float:
    conf = field_confidences(record)
    base_score = sum(conf.values()) / len(conf)
    
    # Critical field check
    critical_missing = False
    if not record.invoice_number or len(record.invoice_number) < 2:
        critical_missing = True
    if not record.invoice_date or not validate_date_format(record.invoice_date):
        critical_missing = True
    if not record.vendor_name:
        critical_missing = True
    if not record.customer_name:
        critical_missing = True
    if record.total is None:
        critical_missing = True
        
    if critical_missing:
        return max(0.0, min(base_score - 0.40, 0.25))
    return base_score


def validate_record(record: InvoiceRecord) -> None:
    mandatory = {
        "invoice title": record.is_invoice,
        "vendor name": bool(record.vendor_name),
        "customer name": bool(record.customer_name),
        "invoice number": bool(record.invoice_number),
        "invoice date": bool(record.invoice_date),
        "total amount": record.total is not None,
    }
    for name, ok in mandatory.items():
        if not ok:
            record.validation_warnings.append(f"missing_or_uncertain_{name.replace(' ', '_')}")
    if record.tax is not None and record.total is not None and record.tax > record.total:
        record.validation_warnings.append("tax_exceeds_total")


def duplicate_fingerprint(record: InvoiceRecord) -> str:
    if not (
        record.vendor_name_normalized
        and record.invoice_number
        and record.total
        and record.invoice_date
    ):
        return ""
    return stable_id(
        record.vendor_name_normalized,
        record.invoice_number.upper(),
        f"{record.total:.2f}",
        record.invoice_date,
        prefix="dup_",
    )
