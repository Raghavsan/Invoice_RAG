from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def normalize_page_image(image_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Lightweight denoise/contrast pass for scanned invoices."""
    image_path = Path(image_path)
    output_path = Path(output_path) if output_path else image_path.with_name(f"{image_path.stem}_normalized.png")
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    out = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    Image.fromarray(np.asarray(out)).save(output_path)
    return output_path

