from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from invoice_rag.schemas import PageGeometry, RenderedPage
from invoice_rag.utils import stable_id


def render_pdf_pages(pdf_path: Path, output_dir: Path, dpi: int = 200) -> list[RenderedPage]:
    """Render PDF pages and store image/PDF coordinate transforms.

    Requires PyMuPDF (`fitz`) at runtime. This is intentionally isolated so the
    rest of the pipeline can be imported without PyMuPDF installed.
    """
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for rendering. Use the .venv2 environment here.") from exc

    pdf_path = pdf_path.expanduser().resolve()
    document_id = stable_id(str(pdf_path), prefix="doc_")
    doc_output_dir = output_dir / document_id
    doc_output_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[RenderedPage] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(str(pdf_path)) as doc:
        for page_index, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image_path = doc_output_dir / f"page_{page_index:04d}.png"
            pix.save(str(image_path))
            rect = page.rect
            geometry = PageGeometry(
                page_number=page_index,
                page_width_pts=float(rect.width),
                page_height_pts=float(rect.height),
                page_image_width_px=int(pix.width),
                page_image_height_px=int(pix.height),
                dpi=dpi,
                rotation=int(page.rotation or 0),
            )
            embedded_text = page.get_text("text") or ""
            embedded_words = [
                (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]), int(w[5]), int(w[6]), int(w[7]))
                for w in page.get_text("words")
            ]
            rendered.append(
                RenderedPage(
                    document_id=document_id,
                    source_file=str(pdf_path),
                    page_number=page_index,
                    image_path=str(image_path),
                    geometry=geometry,
                    embedded_text=embedded_text,
                    embedded_words=embedded_words,
                )
            )
    return rendered


def render_document_pages(source_path: Path, output_dir: Path, dpi: int = 200) -> list[RenderedPage]:
    """Render either a PDF or a single raster invoice scan into page images."""
    source_path = source_path.expanduser().resolve()
    if source_path.suffix.lower() == ".pdf":
        return render_pdf_pages(source_path, output_dir, dpi=dpi)
    if source_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        raise ValueError(f"Unsupported invoice format: {source_path.suffix}")

    document_id = stable_id(str(source_path), prefix="doc_")
    doc_output_dir = output_dir / document_id
    doc_output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[RenderedPage] = []
    with Image.open(source_path) as source:
        for page_index in range(getattr(source, "n_frames", 1)):
            source.seek(page_index)
            image = ImageOps.exif_transpose(source.copy()).convert("RGB")
            image_path = doc_output_dir / f"page_{page_index + 1:04d}.png"
            image.save(image_path)
            width_px, height_px = image.size
            rendered.append(
                RenderedPage(
                    document_id=document_id,
                    source_file=str(source_path),
                    page_number=page_index + 1,
                    image_path=str(image_path),
                    geometry=PageGeometry(
                        page_number=page_index + 1,
                        page_width_pts=width_px * 72.0 / dpi,
                        page_height_pts=height_px * 72.0 / dpi,
                        page_image_width_px=width_px,
                        page_image_height_px=height_px,
                        dpi=dpi,
                    ),
                    embedded_text="",
                )
            )
    return rendered

