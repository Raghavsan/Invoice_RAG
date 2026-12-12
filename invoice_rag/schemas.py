from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class PageGeometry:
    page_number: int
    page_width_pts: float
    page_height_pts: float
    page_image_width_px: int
    page_image_height_px: int
    dpi: int
    rotation: int = 0

    @property
    def x_scale(self) -> float:
        return self.page_width_pts / max(self.page_image_width_px, 1)

    @property
    def y_scale(self) -> float:
        return self.page_height_pts / max(self.page_image_height_px, 1)

    def image_bbox_to_pdf_pts(self, bbox: BBox) -> BBox:
        return BBox(
            x0=bbox.x0 * self.x_scale,
            y0=bbox.y0 * self.y_scale,
            x1=bbox.x1 * self.x_scale,
            y1=bbox.y1 * self.y_scale,
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["x_scale_image_px_to_pdf_pts"] = self.x_scale
        data["y_scale_image_px_to_pdf_pts"] = self.y_scale
        return data


@dataclass
class RenderedPage:
    document_id: str
    source_file: str
    page_number: int
    image_path: str
    geometry: PageGeometry
    embedded_text: str = ""
    embedded_words: list[tuple[float, float, float, float, str, int, int, int]] = field(default_factory=list)


@dataclass
class OCRSpan:
    text: str
    bbox_image_px: BBox
    bbox_pdf_pts: BBox
    confidence: float
    source: str
    language: str = "unknown"
    script: str = "unknown"
    is_handwritten: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox_image_px": self.bbox_image_px.as_dict(),
            "bbox_pdf_pts": self.bbox_pdf_pts.as_dict(),
            "confidence": self.confidence,
            "source": self.source,
            "language": self.language,
            "script": self.script,
            "is_handwritten": self.is_handwritten,
        }


@dataclass
class OCRPage:
    rendered_page: RenderedPage
    spans: list[OCRSpan] = field(default_factory=list)
    text: str = ""
    language_hints: list[str] = field(default_factory=list)
    mean_confidence: float = 0.0
    needs_vlm_repair: bool = False
    repair_reasons: list[str] = field(default_factory=list)


@dataclass
class ExtractedField:
    field_name: str
    value: str
    page_number: int | None = None
    bbox_image_px: BBox | None = None
    confidence: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "value": self.value,
            "page_number": self.page_number,
            "bbox_image_px": self.bbox_image_px.as_dict() if self.bbox_image_px else None,
            "confidence": self.confidence,
        }


@dataclass
class LineItem:
    description: str = ""
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None  # maps to total_price_before_vat
    currency_raw: str = ""
    currency_normalized: str = ""
    confidence: float = 0.0
    item_code: str = ""
    unit_of_measurement: str = ""
    page_number: int | None = None
    bbox_image_px: BBox | None = None


@dataclass
class InvoiceRecord:
    document_id: str
    source_file: str
    is_invoice: bool = False
    invoice_number: str = ""
    invoice_date: str = ""
    due_date: str = ""
    vendor_name: str = ""
    vendor_name_normalized: str = ""
    customer_name: str = ""
    customer_name_normalized: str = ""
    currency_raw: str = ""
    currency_normalized: str = ""
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    payment_terms: str = ""
    po_number: str = ""
    
    # New required fields
    vendor_address: str = ""
    vendor_vat_id: str = ""
    customer_address: str = ""
    customer_vat_id: str = ""
    wht: float | None = None
    net_amount_after_wht: float | None = None
    vendor_bank_name: str = ""
    vendor_bank_account_name: str = ""
    vendor_bank_account_number: str = ""
    vendor_bank_swift: str = ""
    description: str = ""

    line_items: list[LineItem] = field(default_factory=list)
    extracted_fields: dict[str, ExtractedField] = field(default_factory=dict)
    field_confidence: dict[str, float] = field(default_factory=dict)
    validation_warnings: list[str] = field(default_factory=list)
    duplicate_fingerprint: str = ""
    duplicate_of: str = ""
    parse_confidence: float = 0.0


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    source_file: str
    page_number: int
    content: str
    content_type: Literal["header", "table", "totals", "text", "field"]
    spans: list[OCRSpan] = field(default_factory=list)
    ocr_confidence: float = 0.0
    language_hints: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def chroma_metadata(self) -> dict[str, str | int | float | bool]:
        meta: dict[str, Any] = dict(self.metadata)
        meta.update(
            {
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "source_file": self.source_file,
                "page_number": self.page_number,
                "content_type": self.content_type,
                "ocr_confidence": self.ocr_confidence,
                "language_hints": ",".join(self.language_hints),
            }
        )
        return sanitize_metadata(meta)


def sanitize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if value is None:
            sanitized[key] = ""
        elif isinstance(value, Path):
            sanitized[key] = str(value)
        elif isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized

