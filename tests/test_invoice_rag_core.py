"""Comprehensive tests for the Invoice RAG core pipeline.

Run with:
    PYTHONPATH=. .venv2/bin/python -m pytest tests/ -v
    # or without pytest:
    PYTHONPATH=. .venv2/bin/python tests/test_invoice_rag_core.py
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Schema / geometry tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCoordinateTransform(unittest.TestCase):
    def test_image_bbox_to_pdf_pts(self):
        from invoice_rag.schemas import BBox, PageGeometry
        geometry = PageGeometry(
            page_number=1,
            page_width_pts=600,
            page_height_pts=800,
            page_image_width_px=1200,
            page_image_height_px=1600,
            dpi=144,
        )
        bbox = geometry.image_bbox_to_pdf_pts(BBox(100, 200, 300, 400))
        self.assertEqual(bbox.as_dict(), {"x0": 50.0, "y0": 100.0, "x1": 150.0, "y1": 200.0})

    def test_scale_factors(self):
        from invoice_rag.schemas import PageGeometry
        geo = PageGeometry(1, 595.0, 842.0, 2480, 3508, 300)
        self.assertAlmostEqual(geo.x_scale, 595.0 / 2480, places=6)
        self.assertAlmostEqual(geo.y_scale, 842.0 / 3508, places=6)

    def test_page_geometry_as_dict_includes_scales(self):
        from invoice_rag.schemas import PageGeometry
        geo = PageGeometry(1, 595.0, 842.0, 2480, 3508, 300)
        d = geo.as_dict()
        self.assertIn("x_scale_image_px_to_pdf_pts", d)
        self.assertIn("y_scale_image_px_to_pdf_pts", d)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval confidence formula
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrievalConfidence(unittest.TestCase):
    def test_formula_is_fixed(self):
        from invoice_rag.retrieval.confidence import retrieval_confidence
        self.assertEqual(retrieval_confidence(1, 0.5, 0.8, 0.9, 1), 0.84)

    def test_clamp_prevents_out_of_range(self):
        from invoice_rag.retrieval.confidence import retrieval_confidence
        # All inputs above 1 should be clamped
        score = retrieval_confidence(2.0, 3.0, -1.0, 0.5, 10.0)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_zero_inputs_return_zero(self):
        from invoice_rag.retrieval.confidence import retrieval_confidence
        self.assertEqual(retrieval_confidence(0, 0, 0, 0, 0), 0.0)

    def test_full_exact_match_boosts_score(self):
        from invoice_rag.retrieval.confidence import retrieval_confidence
        score_with_exact = retrieval_confidence(0.5, 0.5, 0.5, 0.5, 1.0)
        score_without_exact = retrieval_confidence(0.5, 0.5, 0.5, 0.5, 0.0)
        self.assertGreater(score_with_exact, score_without_exact)


# ─────────────────────────────────────────────────────────────────────────────
# Currency normalisation
# ─────────────────────────────────────────────────────────────────────────────

class TestCurrencyNormalization(unittest.TestCase):
    def test_sgd_variants(self):
        from invoice_rag.currency import normalize_currency
        self.assertEqual(normalize_currency("S$"), "SGD")
        self.assertEqual(normalize_currency("SGD"), "SGD")
        self.assertEqual(normalize_currency("SG$"), "SGD")

    def test_inr(self):
        from invoice_rag.currency import normalize_currency
        self.assertEqual(normalize_currency("₹"), "INR")

    def test_yen_disambiguation_jpy(self):
        from invoice_rag.currency import normalize_currency
        self.assertEqual(normalize_currency("¥", "JPY invoice Japan yen"), "JPY")

    def test_yen_disambiguation_cny(self):
        from invoice_rag.currency import normalize_currency
        self.assertEqual(normalize_currency("¥", "CNY China RMB yuan"), "CNY")

    def test_unknown_returns_raw_uppercased(self):
        from invoice_rag.currency import normalize_currency
        self.assertEqual(normalize_currency("XYZ"), "XYZ")


# ─────────────────────────────────────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────────────────────────────────────

class TestLanguageDetection(unittest.TestCase):
    def test_cjk_and_english(self):
        from invoice_rag.language import language_hints_from_text
        hints = language_hints_from_text("Bean curd 豆干 invoice")
        self.assertIn("zh", hints)
        self.assertIn("en", hints)

    def test_pure_english(self):
        from invoice_rag.language import language_hints_from_text
        hints = language_hints_from_text("Tax Invoice Number Date Total Amount")
        self.assertIn("en", hints)

    def test_arabic_numerals_only(self):
        from invoice_rag.language import language_hints_from_text
        # Numeric-only text should not crash
        hints = language_hints_from_text("123.45 9.00 SGD")
        self.assertIsInstance(hints, list)


# ─────────────────────────────────────────────────────────────────────────────
# Invoice field extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestInvoiceExtraction(unittest.TestCase):
    def _make_ocr_page(self, text: str):
        """Create a minimal OCRPage object for testing."""
        from invoice_rag.schemas import BBox, OCRPage, OCRSpan, PageGeometry, RenderedPage
        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        rp = RenderedPage("doc_test", "/fake/invoice.pdf", 1, "/tmp/fake.png", geo, text)
        span = OCRSpan(text, BBox(0, 0, 595, 842), BBox(0, 0, 595, 842), 0.90, "embedded_text")
        return OCRPage(rp, [span], text, ["en"], 0.90, False, [])

    def test_extracts_sgd_invoice(self):
        from invoice_rag.ingestion.extract import extract_invoice_record
        text = (
            "TAX INVOICE\n"
            "MALT & WINE ASIA PTE. LTD.\n"
            "Invoice No: IV-042220\n"
            "Date: 15/03/2023\n"
            "Bill To: Millionaires Taste Pte Ltd\n"
            "S$ 407.66\n"
            "Total SGD 407.66\n"
        )
        page = self._make_ocr_page(text)
        record = extract_invoice_record("doc_test", "/fake/invoice.pdf", [page])
        self.assertTrue(record.is_invoice)
        self.assertEqual(record.invoice_number, "IV-042220")
        self.assertEqual(record.total, 407.66)
        self.assertIn("MALT", record.vendor_name)

    def test_duplicate_fingerprint_is_deterministic(self):
        from invoice_rag.ingestion.extract import extract_invoice_record
        text = (
            "INVOICE\nVendor Corp Pte Ltd\n"
            "Invoice No: INV-001\nDate: 01/01/2024\n"
            "Total SGD 100.00\nCustomer Corp\n"
        )
        page = self._make_ocr_page(text)
        r1 = extract_invoice_record("doc_a", "/a.pdf", [page])
        r2 = extract_invoice_record("doc_b", "/b.pdf", [page])
        # Same content → same fingerprint, different document_ids
        if r1.duplicate_fingerprint and r2.duplicate_fingerprint:
            self.assertEqual(r1.duplicate_fingerprint, r2.duplicate_fingerprint)


# ─────────────────────────────────────────────────────────────────────────────
# Chunk generation
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkGeneration(unittest.TestCase):
    def test_spans_are_grouped_into_layout_rows(self):
        from invoice_rag.ingestion.chunk import group_spans_by_row
        from invoice_rag.schemas import BBox, OCRSpan

        spans = [
            OCRSpan("Qty", BBox(200, 10, 230, 20), BBox(200, 10, 230, 20), 0.9, "paddle"),
            OCRSpan("Item", BBox(10, 10, 40, 20), BBox(10, 10, 40, 20), 0.9, "paddle"),
            OCRSpan("2", BBox(200, 30, 210, 40), BBox(200, 30, 210, 40), 0.9, "paddle"),
        ]
        rows = group_spans_by_row(spans)
        self.assertEqual([[span.text for span in row] for row in rows], [["Item", "Qty"], ["2"]])

    def test_chunks_include_bbox_metadata(self):
        from invoice_rag.ingestion.chunk import build_chunks
        from invoice_rag.schemas import BBox, InvoiceRecord, OCRPage, OCRSpan, PageGeometry, RenderedPage

        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        rp = RenderedPage("doc_chunk_test", "/x.pdf", 1, "/tmp/x.png", geo, "")
        span = OCRSpan("Total SGD 100.00", BBox(50, 700, 400, 740), BBox(24, 336, 192, 355), 0.92, "embedded_text")
        page = OCRPage(rp, [span], "Total SGD 100.00", ["en"], 0.92, False, [])
        record = InvoiceRecord("doc_chunk_test", "/x.pdf", is_invoice=True, invoice_number="INV-001")
        chunks = build_chunks(record, [page])
        self.assertTrue(len(chunks) >= 1)
        # All page chunks should have geometry in metadata
        page_chunks = [c for c in chunks if c.page_number == 1 and c.content_type != "field"]
        for chunk in page_chunks:
            self.assertIn("page_width_pts", chunk.metadata)
            self.assertIn("dpi", chunk.metadata)

    def test_summary_chunk_carries_invoice_fields(self):
        from invoice_rag.ingestion.chunk import build_chunks
        from invoice_rag.schemas import BBox, InvoiceRecord, OCRPage, OCRSpan, PageGeometry, RenderedPage

        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        rp = RenderedPage("doc_sum_test", "/y.pdf", 1, "/tmp/y.png", geo, "")
        span = OCRSpan("Vendor X", BBox(0, 0, 200, 50), BBox(0, 0, 96, 24), 0.88, "embedded_text")
        page = OCRPage(rp, [span], "Vendor X", ["en"], 0.88, False, [])
        record = InvoiceRecord(
            "doc_sum_test", "/y.pdf",
            is_invoice=True,
            invoice_number="A1234",
            vendor_name="Vendor X",
            total=500.0,
            invoice_date="2024-01-15",
        )
        chunks = build_chunks(record, [page])
        summary = next((c for c in chunks if c.content_type == "field"), None)
        self.assertIsNotNone(summary)
        self.assertIn("invoice_number", summary.metadata)
        self.assertEqual(summary.metadata["invoice_number"], "A1234")


# ─────────────────────────────────────────────────────────────────────────────
# SQLite DB layer
# ─────────────────────────────────────────────────────────────────────────────

class TestSQLiteStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_invoices.db"

    def tearDown(self):
        self.tmp.cleanup()

    def _make_record(self, doc_id: str = "doc_sqlite_test"):
        from invoice_rag.schemas import InvoiceRecord
        return InvoiceRecord(
            document_id=doc_id,
            source_file="/test/invoice.pdf",
            is_invoice=True,
            invoice_number="INV-9999",
            invoice_date="2024-03-15",
            vendor_name="Test Vendor Pte Ltd",
            vendor_name_normalized="test vendor",
            customer_name="Test Customer",
            customer_name_normalized="test customer",
            currency_raw="SGD",
            currency_normalized="SGD",
            total=999.99,
            tax=89.99,
            parse_confidence=0.85,
            duplicate_fingerprint="dup_abc123",
        )

    def test_upsert_and_read_invoice(self):
        from invoice_rag.db.models import get_connection
        from invoice_rag.db.store import get_invoice, upsert_invoice

        conn = get_connection(self.db_path)
        record = self._make_record()
        upsert_invoice(conn, record, page_count=2)
        conn.commit()

        row = get_invoice(conn, "doc_sqlite_test")
        self.assertIsNotNone(row)
        self.assertEqual(row["invoice_number"], "INV-9999")
        self.assertAlmostEqual(row["total"], 999.99)
        self.assertEqual(row["vendor_name_normalized"], "test vendor")
        conn.close()

    def test_upsert_is_idempotent(self):
        from invoice_rag.db.models import get_connection
        from invoice_rag.db.store import get_invoice, upsert_invoice

        conn = get_connection(self.db_path)
        record = self._make_record()
        upsert_invoice(conn, record)
        upsert_invoice(conn, record)  # second upsert should not raise
        conn.commit()
        row = get_invoice(conn, "doc_sqlite_test")
        self.assertIsNotNone(row)
        conn.close()

    def test_chunk_provenance_roundtrip(self):
        from invoice_rag.db.models import get_connection
        from invoice_rag.db.store import get_chunk_provenance, upsert_chunks, upsert_invoice
        from invoice_rag.schemas import BBox, Chunk, OCRSpan, PageGeometry, RenderedPage

        conn = get_connection(self.db_path)
        record = self._make_record()
        upsert_invoice(conn, record)

        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        span = OCRSpan("Total 999.99", BBox(50, 700, 400, 740), BBox(24, 336, 192, 355), 0.92, "embedded_text")
        chunk = Chunk(
            chunk_id="chunk_test_001",
            document_id="doc_sqlite_test",
            source_file="/test/invoice.pdf",
            page_number=1,
            content="Total 999.99",
            content_type="totals",
            spans=[span],
            ocr_confidence=0.92,
            language_hints=["en"],
            metadata=geo.as_dict(),
        )
        upsert_chunks(conn, [chunk])
        conn.commit()

        row = get_chunk_provenance(conn, "chunk_test_001")
        self.assertIsNotNone(row)
        self.assertAlmostEqual(row["bbox_x0"], 50.0)
        self.assertAlmostEqual(row["bbox_y0"], 700.0)
        self.assertAlmostEqual(row["bbox_x1"], 400.0)
        self.assertAlmostEqual(row["bbox_y1"], 740.0)
        self.assertEqual(row["page_number"], 1)
        conn.close()

    def test_aggregate_by_vendor(self):
        from invoice_rag.db.models import get_connection
        from invoice_rag.db.store import aggregate_by_vendor, upsert_invoice
        from invoice_rag.schemas import InvoiceRecord

        conn = get_connection(self.db_path)
        for i, (vendor, total) in enumerate([("Alpha", 100.0), ("Alpha", 200.0), ("Beta", 50.0)]):
            r = InvoiceRecord(
                document_id=f"doc_{i}",
                source_file=f"/pdf/{i}.pdf",
                is_invoice=True,
                invoice_number=f"INV-{i}",
                invoice_date="2024-01-01",
                vendor_name=vendor,
                vendor_name_normalized=vendor.lower(),
                currency_normalized="SGD",
                total=total,
                parse_confidence=0.8,
            )
            upsert_invoice(conn, r)
        conn.commit()

        rows = aggregate_by_vendor(conn, metric="total")
        self.assertTrue(len(rows) >= 1)
        alpha_row = next((r for r in rows if r["vendor_name_normalized"] == "alpha"), None)
        self.assertIsNotNone(alpha_row)
        self.assertAlmostEqual(alpha_row["sum_value"], 300.0)
        conn.close()

    def test_find_duplicates(self):
        from invoice_rag.db.models import get_connection
        from invoice_rag.db.store import find_duplicates, upsert_invoice
        from invoice_rag.schemas import InvoiceRecord

        conn = get_connection(self.db_path)
        for doc_id in ("doc_dup_a", "doc_dup_b"):
            r = InvoiceRecord(
                document_id=doc_id,
                source_file=f"/{doc_id}.pdf",
                is_invoice=True,
                invoice_number="INV-DUP",
                invoice_date="2024-01-01",
                vendor_name="Dup Vendor",
                vendor_name_normalized="dup vendor",
                currency_normalized="SGD",
                total=100.0,
                duplicate_fingerprint="dup_same_fingerprint",
                parse_confidence=0.8,
            )
            upsert_invoice(conn, r)
        conn.commit()

        groups = find_duplicates(conn)
        self.assertTrue(len(groups) >= 1)
        self.assertEqual(groups[0]["cnt"], 2)
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Multi-hop query classification
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryClassification(unittest.TestCase):
    def test_aggregation_intent(self):
        from invoice_rag.retrieval.sql_retriever import QueryIntent, classify_query
        self.assertEqual(classify_query("Which vendor had the highest total in March?"), QueryIntent.AGGREGATION)
        self.assertEqual(classify_query("Sum of all invoices from SGD"), QueryIntent.AGGREGATION)
        self.assertEqual(classify_query("How many invoices from 2024?"), QueryIntent.AGGREGATION)

    def test_duplicate_intent(self):
        from invoice_rag.retrieval.sql_retriever import QueryIntent, classify_query
        self.assertEqual(classify_query("Find duplicate invoices"), QueryIntent.DUPLICATE)
        self.assertEqual(classify_query("Are there any repeated invoices?"), QueryIntent.DUPLICATE)

    def test_document_qa_intent(self):
        from invoice_rag.retrieval.sql_retriever import QueryIntent, classify_query
        self.assertEqual(classify_query("What is the payment terms on this invoice?"), QueryIntent.DOCUMENT_QA)
        self.assertEqual(classify_query("Who is the vendor on invoice IV-042220?"), QueryIntent.DOCUMENT_QA)

    def test_date_extraction(self):
        from invoice_rag.retrieval.sql_retriever import extract_date_range
        date_from, date_to = extract_date_range("invoices in March 2024")
        self.assertEqual(date_from, "2024-03-01")
        self.assertEqual(date_to, "2024-04-01")

    def test_currency_extraction(self):
        from invoice_rag.retrieval.sql_retriever import extract_currency
        self.assertEqual(extract_currency("total SGD amount"), "SGD")
        self.assertEqual(extract_currency("invoices in CNY"), "CNY")
        self.assertIsNone(extract_currency("no currency here"))

    def test_metric_extraction(self):
        from invoice_rag.retrieval.sql_retriever import extract_metric
        self.assertEqual(extract_metric("which vendor had the highest tax?"), "tax")
        self.assertEqual(extract_metric("sum of subtotals"), "subtotal")
        self.assertEqual(extract_metric("total amount due"), "total")


# ─────────────────────────────────────────────────────────────────────────────
# BM25 tokenizer
# ─────────────────────────────────────────────────────────────────────────────

class TestBM25(unittest.TestCase):
    def test_scores_are_non_negative(self):
        from invoice_rag.retrieval.hybrid import bm25_scores
        docs = ["invoice total sgd 100", "receipt payment 50", "no match here"]
        scores = bm25_scores("invoice total", docs, [{}, {}, {}])
        self.assertTrue(all(s >= 0 for s in scores))

    def test_relevant_doc_scores_higher(self):
        from invoice_rag.retrieval.hybrid import bm25_scores
        docs = ["invoice total sgd 407.66", "unrelated content about food"]
        scores = bm25_scores("invoice total sgd", docs, [{}, {}])
        self.assertGreater(scores[0], scores[1])


# ─────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────

class TestUtils(unittest.TestCase):
    def test_stable_id_is_deterministic(self):
        from invoice_rag.utils import stable_id
        a = stable_id("vendor", "INV-001", "100.00", "2024-01-01", prefix="dup_")
        b = stable_id("vendor", "INV-001", "100.00", "2024-01-01", prefix="dup_")
        self.assertEqual(a, b)

    def test_stable_id_changes_with_input(self):
        from invoice_rag.utils import stable_id
        a = stable_id("vendor_a", "INV-001")
        b = stable_id("vendor_b", "INV-001")
        self.assertNotEqual(a, b)

    def test_normalize_name_strips_company_suffixes(self):
        from invoice_rag.utils import normalize_name
        self.assertEqual(normalize_name("Malt & Wine Asia Pte. Ltd."), normalize_name("Malt Wine Asia"))

    def test_normalize_spaces(self):
        from invoice_rag.utils import normalize_spaces
        self.assertEqual(normalize_spaces("hello   world\n\n\n\nbye"), "hello world\n\nbye")


# ─────────────────────────────────────────────────────────────────────────────
# Fuzzy matching and coordinate provenance tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFuzzyProvenance(unittest.TestCase):
    def test_fuzzy_span_match_success(self):
        from invoice_rag.ingestion.extract import fuzzy_span_match
        # Exact substring
        self.assertTrue(fuzzy_span_match("standard chartered", "standard chartered bank"))
        # Character substitutions (typos)
        self.assertTrue(fuzzy_span_match("scblsg22xxx", "scblsg22xxo"))  # 1 typo
        self.assertTrue(fuzzy_span_match("24-0-000415-8", "24-o-ooo415-8"))  # OCR O/0 confusion
        self.assertTrue(fuzzy_span_match("dbs bank", "dbs bonk"))  # Word typo

    def test_fuzzy_span_match_failure_on_short(self):
        from invoice_rag.ingestion.extract import fuzzy_span_match
        # Short strings should fail to prevent noise/false positives (length < 4 check)
        self.assertFalse(fuzzy_span_match("s$", "5$", threshold=0.82))

    def test_find_provenance_for_text_fuzzy(self):
        from invoice_rag.ingestion.extract import find_provenance_for_text
        from invoice_rag.schemas import BBox, OCRPage, OCRSpan, PageGeometry, RenderedPage
        
        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        rp = RenderedPage("doc_test", "/fake/invoice.pdf", 1, "/tmp/fake.png", geo, "")
        
        # OCR typo: "SCBLSG22XXO" instead of "SCBLSG22XXX"
        span = OCRSpan("Bank SWIFT: SCBLSG22XXO", BBox(10, 20, 100, 40), BBox(10, 20, 100, 40), 0.90, "embedded_text")
        page = OCRPage(rp, [span], "Bank SWIFT: SCBLSG22XXO", ["en"], 0.90, False, [])
        
        p_num, bbox = find_provenance_for_text("SCBLSG22XXX", [page])
        self.assertEqual(p_num, 1)
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox.x0, 10)

    def test_find_provenance_for_text_short_strict(self):
        from invoice_rag.ingestion.extract import find_provenance_for_text
        from invoice_rag.schemas import BBox, OCRPage, OCRSpan, PageGeometry, RenderedPage
        
        geo = PageGeometry(1, 595, 842, 1240, 1754, 150)
        rp = RenderedPage("doc_test", "/fake/invoice.pdf", 1, "/tmp/fake.png", geo, "")
        
        # Two-word value "DBS Bank"
        span1 = OCRSpan("DBS", BBox(10, 20, 50, 40), BBox(10, 20, 50, 40), 0.90, "embedded_text")
        span2 = OCRSpan("Other Bank details", BBox(100, 200, 200, 220), BBox(100, 200, 200, 220), 0.90, "embedded_text")
        page = OCRPage(rp, [span1, span2], "DBS\nOther Bank details", ["en"], 0.90, False, [])
        
        p_num, bbox = find_provenance_for_text("DBS Bank", [page])
        self.assertIsNone(bbox)


if __name__ == "__main__":
    unittest.main(verbosity=2)
