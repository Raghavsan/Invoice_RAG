"""Compare text-layer, PaddleOCR and Surya on ten labeled first pages."""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

import fitz
from PIL import Image

from invoice_rag.config import PROJECT_ROOT
from invoice_rag.ingestion.extract import extract_invoice_record
from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline
from invoice_rag.schemas import PageGeometry, RenderedPage
from invoice_rag.utils import stable_id

ROOT = PROJECT_ROOT
EVAL = ROOT / "data" / "invoice_rag_eval"
ALIASES = {"vendor_name": "vendor_legal_entity", "total_amount_before_vat": "total_amount_before_vat_gst", "total_amount": "total_amount_after_vat_gst"}


def norm(value: object) -> str:
    return "".join(re.findall(r"[\w]+", re.sub(r"<[^>]+>", "", str(value or "")).casefold()))


def fields_for(path: Path) -> dict[str, str]:
    data = json.loads((EVAL / "ground_truth" / f"{path.stem}.json").read_text(encoding="utf-8"))
    return {ALIASES.get(row["field"], row["field"]): str(row.get("value") or "") for row in data.get("metadata", [])}


def main() -> None:
    selected = []
    for path in sorted((EVAL / "documents").glob("*.pdf")):
        with fitz.open(path) as document:
            embedded = sum(len(page.get_text("text")) for page in document)
        selected.append((path, embedded > 0))
    digital = [row for row in selected if row[1]][:5]
    scanned = [row for row in selected if not row[1]][:5]
    sample = digital + scanned
    if len(sample) != 10:
        raise RuntimeError(f"Need 5 embedded-text and 5 image-only invoices; found {len(sample)}")

    output = {"sample": [path.name for path, _ in sample], "page_scope": "first page only", "arms": {}}
    for engine in ("embedded", "paddle", "surya"):
        config = OCRConfig(
            use_surya=engine == "surya",
            use_paddle=engine == "paddle",
            use_embedded_text=True,
            # OCR engines remain measurable on scans, while native PDF text avoids
            # expensive and usually less accurate image OCR on digital documents.
            prefer_embedded_text=True,
            paddle_lang="en",
        )
        pipeline = OCRPipeline(config)
        init_started = time.perf_counter()
        init_error = None
        try:
            pipeline.initialize()
        except Exception as exc:
            init_error = f"{type(exc).__name__}: {exc}"
        init_ms = (time.perf_counter() - init_started) * 1000
        if init_error:
            output["arms"][engine] = {"initialization_ms": round(init_ms, 2), "error": init_error}
            continue

        per_doc = []
        correct = total = 0
        for path, _ in sample:
            started = time.perf_counter()
            with fitz.open(path) as document:
                page = document[0]
                rect = page.rect
                dpi = 150
                pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
                image_path = EVAL / "rendered_benchmark" / engine / f"{stable_id(path.name)}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                pix.save(image_path)
                rendered = RenderedPage(
                    document_id=stable_id(path.stem, prefix="eval_"),
                    source_file=str(path),
                    page_number=1,
                    image_path=str(image_path),
                    geometry=PageGeometry(1, rect.width, rect.height, pix.width, pix.height, dpi),
                    embedded_text=page.get_text("text") or "",
                    embedded_words=[(float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]), int(w[5]), int(w[6]), int(w[7])) for w in page.get_text("words")],
                )
            render_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            ocr_page = pipeline.parse_page(rendered)
            ocr_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            record = extract_invoice_record(rendered.document_id, str(path), [ocr_page])
            extract_ms = (time.perf_counter() - started) * 1000
            prediction = {name: field.value for name, field in record.extracted_fields.items()}
            expected = {name: value for name, value in fields_for(path).items() if value.strip()}
            matched = sum(norm(prediction.get(name, "")) == norm(value) for name, value in expected.items())
            correct += matched
            total += len(expected)
            per_doc.append({"file": path.name, "document_kind": "embedded_text" if rendered.embedded_text.strip() else "image_only", "render_ms": round(render_ms, 2), "ocr_ms": round(ocr_ms, 2), "extract_ms": round(extract_ms, 2), "ocr_spans": len(ocr_page.spans), "fields_exact": matched, "fields_labeled": len(expected)})
            print(f"{engine}: {path.name}: OCR {ocr_ms:.0f} ms, exact fields {matched}/{len(expected)}", flush=True)
        output["arms"][engine] = {
            "model_initialization_ms": round(init_ms, 2),
            "field_exact_accuracy": correct / total if total else 0.0,
            "fields_correct": correct,
            "fields_labeled": total,
            "render_p50_ms": round(statistics.median(row["render_ms"] for row in per_doc), 2),
            "ocr_p50_ms": round(statistics.median(row["ocr_ms"] for row in per_doc), 2),
            "extract_p50_ms": round(statistics.median(row["extract_ms"] for row in per_doc), 2),
            "documents": per_doc,
        }
        print(engine, json.dumps({key: value for key, value in output["arms"][engine].items() if key != "documents"}))

    path = EVAL / "ocr_engine_benchmark.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
