from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass
class VLMRepairResult:
    repaired_text: str
    model: str
    confidence: float
    error: str = ""


class OllamaVLMRepair:
    def __init__(
        self,
        primary_model: str = "qwen2.5vl:7b",
        fallback_model: str = "minicpm-v",
        endpoint: str = "http://localhost:11434/api/generate",
        timeout: int = 120,
    ):
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.endpoint = endpoint
        self.timeout = timeout

    def repair_invoice_region(self, image_path: str | Path, context: str = "") -> VLMRepairResult:
        prompt = (
            "You are repairing OCR for a financial invoice image crop/page. "
            "Transcribe only visible invoice text, especially handwritten numbers, dates, totals, "
            "currency symbols, invoice numbers, and table cells. Do not infer missing values. "
            "Return plain text only. Existing OCR context follows:\n"
            f"{context[:3000]}"
        )
        for model in (self.primary_model, self.fallback_model):
            result = self._call(model, image_path, prompt)
            if result.repaired_text:
                return result
        return VLMRepairResult("", self.fallback_model, 0.0, "all_vlm_attempts_failed")

    def extract_invoice_fields(self, image_path: str | Path) -> dict[str, Any]:
        """Ask the VLM to extract a structured JSON object representing all 22 required fields."""
        prompt = (
            "You are a structured financial data extractor. Analyze this invoice image and extract the following fields in strict JSON format. "
            "Do not add markdown formatting or extra text. If a field is not present, set it to null.\n"
            "JSON Keys:\n"
            "- po_number: Alphanumeric PO number(s)\n"
            "- invoice_number: Invoice identifier\n"
            "- invoice_date: Issue date (format: YYYY-MM-DD if possible)\n"
            "- payment_terms: Credit terms (e.g. Net 30, COD)\n"
            "- due_date: Pay-by date (format: YYYY-MM-DD if possible)\n"
            "- vendor_legal_entity: Registered business name of the vendor (seller)\n"
            "- vendor_address: Registered address of the vendor\n"
            "- vendor_vat_id: Vendor's VAT or GST number\n"
            "- customer_legal_entity: Registered name of the customer (buyer)\n"
            "- customer_address: Address of the customer\n"
            "- customer_vat_id: Customer's VAT/GST ID\n"
            "- description: Overall summary description of goods/services\n"
            "- currency: 3-letter ISO code (e.g. SGD, USD, EUR)\n"
            "- total_amount_before_vat_gst: Subtotal amount before tax (numeric only)\n"
            "- vat_gst: Total VAT/GST amount charged (numeric only)\n"
            "- total_amount_after_vat_gst: Grand total amount including tax (numeric only)\n"
            "- wht: Withholding tax amount (numeric only, if any)\n"
            "- net_amount_after_wht: Payable amount after WHT deduction (numeric only)\n"
            "- vendor_bank_name: Name of bank for payment\n"
            "- vendor_bank_account_name: Name of account holder\n"
            "- vendor_bank_account_number: Account number\n"
            "- vendor_bank_swift: Bank SWIFT/BIC code\n"
            "- line_items: A list of objects containing: item_code, item_description, unit_of_measurement, quantity, unit_price, total_price_before_vat\n"
            "\n"
            "Return ONLY a valid JSON block, starting with { and ending with }."
        )
        import json
        import re

        for model in (self.primary_model, self.fallback_model):
            res = self._call(model, image_path, prompt)
            if res.repaired_text:
                # Strip potential markdown fence markers
                cleaned = res.repaired_text
                cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.I)
                cleaned = re.sub(r"^```\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
                cleaned = cleaned.strip()
                try:
                    data = json.loads(cleaned)
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        return {}

    def _call(self, model: str, image_path: str | Path, prompt: str) -> VLMRepairResult:
        try:
            image_bytes = Path(image_path).read_bytes()
            payload: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 16384,
                },
            }
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            response.raise_for_status()
            text = (response.json().get("response") or "").strip()
            return VLMRepairResult(text, model, confidence=0.68 if text else 0.0)
        except Exception as exc:
            return VLMRepairResult("", model, 0.0, f"{type(exc).__name__}: {exc}")

