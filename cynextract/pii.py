"""Privacy by design: sensitive values are masked in every default output.

* ID numbers: first 8 digits masked (mirrors the UIDAI "masked" convention of
  showing only the last 4 digits).
* A redaction helper blacks out the corresponding region of the page image
  before it is stored or displayed.
"""
from __future__ import annotations

import cv2
import numpy as np

SENSITIVE = {"id_number"}


def mask_value(field: str, value):
    if field == "id_number" and isinstance(value, str) and len(value) == 12:
        return "XXXX XXXX " + value[8:]
    return value


def redact_region(img: np.ndarray, bbox: tuple[int, int, int, int], fraction: float = 0.66) -> np.ndarray:
    """Black out the leading `fraction` of the box (first 8 of 12 digits)."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = bbox
    cv2.rectangle(out, (x0 - 2, y0 - 2), (int(x0 + (x1 - x0) * fraction), y1 + 2), (0, 0, 0), -1)
    return out
