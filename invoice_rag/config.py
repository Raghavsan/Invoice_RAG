from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVOICE_DIR = (
    PROJECT_ROOT
    / "project2_invoices"
    / "Invoice_Dataset _Human_Reviewed"
    / "Reverie"
)
DEFAULT_WORK_DIR = PROJECT_ROOT / "data" / "invoice_rag"
DEFAULT_CHROMA_PATH = PROJECT_ROOT / "data" / "invoice_rag" / "chroma"
DEFAULT_COLLECTION = "reverie_invoices"

BGE_M3_MODEL = "BAAI/bge-m3"
PRIMARY_VLM_MODEL = "qwen2.5vl:7b"
FALLBACK_VLM_MODEL = "minicpm-v"


@dataclass(frozen=True)
class PipelineConfig:
    invoice_dir: Path = DEFAULT_INVOICE_DIR
    work_dir: Path = DEFAULT_WORK_DIR
    render_dpi: int = 200
    ocr_low_confidence_threshold: float = 0.72
    required_field_confidence_threshold: float = 0.70
    vlm_primary_model: str = PRIMARY_VLM_MODEL
    vlm_fallback_model: str = FALLBACK_VLM_MODEL
    embedding_model: str = BGE_M3_MODEL
    chroma_path: Path = DEFAULT_CHROMA_PATH
    collection_name: str = DEFAULT_COLLECTION

    @property
    def rendered_dir(self) -> Path:
        return self.work_dir / "rendered_pages"

    @property
    def parsed_dir(self) -> Path:
        return self.work_dir / "parsed"

    @property
    def debug_dir(self) -> Path:
        return self.work_dir / "debug"

