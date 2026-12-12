from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from invoice_rag.language import detect_scripts, language_hints_from_text
from invoice_rag.schemas import BBox, OCRPage, OCRSpan, RenderedPage
from invoice_rag.utils import normalize_spaces


def _iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union of two bounding boxes."""
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a.x1 - a.x0) * (a.y1 - a.y0), 1e-6)
    area_b = max((b.x1 - b.x0) * (b.y1 - b.y0), 1e-6)
    return inter / (area_a + area_b - inter)


def _deduplicate_spans(spans: list[OCRSpan], iou_threshold: float = 0.5) -> list[OCRSpan]:
    """Remove duplicate OCR spans that overlap heavily.

    When Surya, PaddleOCR, and embedded text all fire on the same region
    they can produce near-identical spans.  We keep the highest-confidence
    span for each overlapping cluster.
    """
    if not spans:
        return spans
    # Sort descending by confidence so we keep the best span first
    sorted_spans = sorted(spans, key=lambda s: s.confidence, reverse=True)
    kept: list[OCRSpan] = []
    for span in sorted_spans:
        dominated = False
        for k in kept:
            if _iou(span.bbox_image_px, k.bbox_image_px) >= iou_threshold:
                dominated = True
                break
        if not dominated:
            kept.append(span)
    return kept


@dataclass
class OCRConfig:
    low_confidence_threshold: float = 0.72
    use_surya: bool = True
    use_paddle: bool = True
    use_embedded_text: bool = True
    prefer_embedded_text: bool = True
    paddle_lang: str = "en"


class OCRUnavailable(RuntimeError):
    pass


class OCRPipeline:
    def __init__(self, config: OCRConfig | None = None):
        self.config = config or OCRConfig()
        self._surya_predictors = None
        self._paddle_ocr = None

    def initialize(self) -> None:
        """Load the configured OCR models once, typically during app startup."""
        if self.config.use_surya:
            self._get_surya_predictors()
        if self.config.use_paddle:
            self._get_paddle_ocr()

    def parse_page(self, page: RenderedPage) -> OCRPage:
        spans: list[OCRSpan] = []
        errors: list[str] = []

        has_embedded_text = self.config.use_embedded_text and bool(page.embedded_text.strip())
        if has_embedded_text:
            spans.extend(self._embedded_text_spans(page))

        use_image_ocr = not (has_embedded_text and self.config.prefer_embedded_text and len(page.embedded_text.strip()) >= 30)
        if use_image_ocr and self.config.use_surya:
            try:
                spans.extend(self._surya_spans(page))
            except Exception as exc:
                errors.append(f"surya_unavailable:{type(exc).__name__}:{exc}")

        if use_image_ocr and self.config.use_paddle:
            try:
                spans.extend(self._paddle_spans(page))
            except Exception as exc:
                errors.append(f"paddle_unavailable:{type(exc).__name__}:{exc}")

        spans = _deduplicate_spans(spans)
        text = normalize_spaces("\n".join(span.text for span in spans if span.text.strip()))
        mean_conf = sum(span.confidence for span in spans) / max(len(spans), 1)
        low_conf = bool(spans) and mean_conf < self.config.low_confidence_threshold
        no_text = not text.strip()
        repair_reasons = []
        if low_conf:
            repair_reasons.append("mean_ocr_confidence_below_threshold")
        if no_text:
            repair_reasons.append("no_ocr_text")
        if any(span.is_handwritten for span in spans):
            repair_reasons.append("handwriting_detected")
        repair_reasons.extend(errors)
        return OCRPage(
            rendered_page=page,
            spans=spans,
            text=text,
            language_hints=language_hints_from_text(text),
            mean_confidence=mean_conf,
            needs_vlm_repair=bool(repair_reasons[:3]),
            repair_reasons=repair_reasons,
        )

    def _embedded_text_spans(self, page: RenderedPage) -> list[OCRSpan]:
        text = normalize_spaces(page.embedded_text)
        if not text:
            return []
        if page.embedded_words:
            lines: dict[tuple[int, int], list[tuple[float, float, float, float, str, int, int, int]]] = {}
            for word in page.embedded_words:
                lines.setdefault((word[5], word[6]), []).append(word)
            spans = []
            for words in lines.values():
                words.sort(key=lambda word: word[7])
                bbox = BBox(
                    min(word[0] for word in words) / page.geometry.x_scale,
                    min(word[1] for word in words) / page.geometry.y_scale,
                    max(word[2] for word in words) / page.geometry.x_scale,
                    max(word[3] for word in words) / page.geometry.y_scale,
                )
                line_text = " ".join(word[4] for word in words)
                spans.append(OCRSpan(
                    text=line_text,
                    bbox_image_px=bbox,
                    bbox_pdf_pts=page.geometry.image_bbox_to_pdf_pts(bbox),
                    confidence=0.99,
                    source="embedded_text",
                    language=",".join(language_hints_from_text(line_text)),
                    script=",".join(detect_scripts(line_text)),
                    is_handwritten=False,
                ))
            return spans

        bbox = BBox(0, 0, page.geometry.page_image_width_px, page.geometry.page_image_height_px)
        return [
            OCRSpan(
                text=text,
                bbox_image_px=bbox,
                bbox_pdf_pts=page.geometry.image_bbox_to_pdf_pts(bbox),
                confidence=0.88,
                source="embedded_text",
                language=",".join(language_hints_from_text(text)),
                script=",".join(detect_scripts(text)),
                is_handwritten=False,
            )
        ]

    def _surya_spans(self, page: RenderedPage) -> list[OCRSpan]:
        """Best-effort Surya adapter with a clear failure mode.

        Surya's public API has changed across versions, so this adapter is kept
        defensive. If the installed version differs, the pipeline still records
        the failure and can continue with embedded text or PaddleOCR.
        """
        try:
            from surya.common.surya.schema import TaskNames
            from surya.detection import DetectionPredictor
            from surya.foundation import FoundationPredictor
            from surya.recognition import RecognitionPredictor
        except Exception as exc:
            raise OCRUnavailable("Surya OCR API is not importable in this environment") from exc

        task_names, det_predictor, rec_predictor = self._get_surya_predictors()
        image = Image.open(page.image_path).convert("RGB")
        predictions = rec_predictor(
            [image],
            task_names=[task_names.ocr_with_boxes],
            det_predictor=det_predictor,
            highres_images=[image],
        )
        spans: list[OCRSpan] = []
        for line in getattr(predictions[0], "text_lines", []) or []:
            text = getattr(line, "text", "") or ""
            bbox_values = getattr(line, "bbox", None) or [0, 0, page.geometry.page_image_width_px, page.geometry.page_image_height_px]
            bbox = BBox(*map(float, bbox_values[:4]))
            conf = float(getattr(line, "confidence", 0.80) or 0.80)
            scripts = detect_scripts(text)
            spans.append(
                OCRSpan(
                    text=text,
                    bbox_image_px=bbox,
                    bbox_pdf_pts=page.geometry.image_bbox_to_pdf_pts(bbox),
                    confidence=conf,
                    source="surya",
                    language=",".join(language_hints_from_text(text)),
                    script=",".join(scripts),
                    is_handwritten=looks_handwritten(text, conf),
                )
            )
        return spans

    def _get_surya_predictors(self):
        if self._surya_predictors is None:
            from surya.common.surya.schema import TaskNames
            from surya.detection import DetectionPredictor
            from surya.foundation import FoundationPredictor
            from surya.recognition import RecognitionPredictor

            foundation_predictor = FoundationPredictor()
            self._surya_predictors = (
                TaskNames,
                DetectionPredictor(),
                RecognitionPredictor(foundation_predictor),
            )
        return self._surya_predictors

    def _get_paddle_ocr(self):
        if self._paddle_ocr is None:
            from paddleocr import PaddleOCR

            try:
                self._paddle_ocr = PaddleOCR(lang=self.config.paddle_lang, use_textline_orientation=True)
            except TypeError:
                self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang=self.config.paddle_lang)
        return self._paddle_ocr

    def _paddle_spans(self, page: RenderedPage) -> list[OCRSpan]:
        """PaddleOCR adapter compatible with both v2.x and v3.x APIs.

        v2.x: ocr.ocr(img, cls=True) → list[list[tuple(box, (text, score))]]
        v3.x: ocr.predict(img)       → list[ResultObj] where ResultObj has
              .rec_texts, .rec_scores, .dt_polys (or .dt_boxes)
        """
        try:
            self._paddle_ocr = self._get_paddle_ocr()
        except Exception as exc:
            raise OCRUnavailable("PaddleOCR is not installed") from exc

        spans: list[OCRSpan] = []

        # ── Try v3 predict() API first ─────────────────────────────────────
        try:
            results = self._paddle_ocr.predict(page.image_path)
            for res in results or []:
                # v3: result is a dict-subclass with keys rec_texts/rec_scores/rec_polys
                if not hasattr(res, "get"):
                    raise TypeError("Not a dict-like result")
                texts  = res.get("rec_texts",  None) or []
                scores = res.get("rec_scores", None) or []
                # rec_polys are aligned with rec_texts (one box per recognized text span)
                # dt_polys are raw detected boxes (may differ in count)
                polys  = res.get("rec_polys",  None) \
                      or res.get("rec_boxes",  None) \
                      or res.get("dt_polys",   None) \
                      or res.get("dt_boxes",   None) or []
                for text, conf, box in zip(texts, scores, polys):
                    if not text:
                        continue
                    try:
                        xs = [float(p[0]) for p in box]
                        ys = [float(p[1]) for p in box]
                    except (TypeError, IndexError):
                        xs = [0.0, float(page.geometry.page_image_width_px)]
                        ys = [0.0, float(page.geometry.page_image_height_px)]
                    bbox = BBox(min(xs), min(ys), max(xs), max(ys))
                    spans.append(
                        OCRSpan(
                            text=text,
                            bbox_image_px=bbox,
                            bbox_pdf_pts=page.geometry.image_bbox_to_pdf_pts(bbox),
                            confidence=float(conf),
                            source="paddleocr",
                            language=",".join(language_hints_from_text(text)),
                            script=",".join(detect_scripts(text)),
                            is_handwritten=looks_handwritten(text, float(conf)),
                        )
                    )
            return spans
        except Exception:
            pass  # fall through to v2 path


        # ── Fall back to v2 ocr() API ──────────────────────────────────────
        try:
            result = self._paddle_ocr.ocr(page.image_path, cls=True)
        except TypeError:
            result = self._paddle_ocr.ocr(page.image_path)
        for block in result or []:
            for item in block or []:
                try:
                    box, payload = item
                    text, conf = payload
                except (ValueError, TypeError):
                    continue
                xs = [float(point[0]) for point in box]
                ys = [float(point[1]) for point in box]
                bbox = BBox(min(xs), min(ys), max(xs), max(ys))
                spans.append(
                    OCRSpan(
                        text=text,
                        bbox_image_px=bbox,
                        bbox_pdf_pts=page.geometry.image_bbox_to_pdf_pts(bbox),
                        confidence=float(conf),
                        source="paddleocr",
                        language=",".join(language_hints_from_text(text)),
                        script=",".join(detect_scripts(text)),
                        is_handwritten=looks_handwritten(text, float(conf)),
                    )
                )
        return spans


def looks_handwritten(text: str, confidence: float) -> bool:
    if confidence < 0.45 and re.search(r"\d", text or ""):
        return True
    if len(text or "") <= 4 and confidence < 0.60:
        return True
    return False


def merge_duplicate_spans(spans: list[OCRSpan]) -> list[OCRSpan]:
    seen: set[tuple[str, int, int]] = set()
    merged: list[OCRSpan] = []
    for span in spans:
        key = (normalize_spaces(span.text).lower(), round(span.bbox_image_px.x0 / 10), round(span.bbox_image_px.y0 / 10))
        if key in seen:
            continue
        seen.add(key)
        merged.append(span)
    return merged
