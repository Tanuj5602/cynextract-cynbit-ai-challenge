"""Field-level correctness used both for the confidence-model labels and for the
final evaluation (one definition, no leakage between them)."""
from __future__ import annotations

from rapidfuzz import fuzz

from .schemas import spec
from .validators import norm_text


def is_correct(doc_type: str, field: str, pred, truth) -> bool:
    if pred is None:
        return False
    vt = spec(doc_type, field).vtype
    if vt == "money":
        return abs(float(pred) - float(truth)) <= 0.51
    if vt == "address":
        return fuzz.ratio(norm_text(str(pred)), norm_text(str(truth))) >= 92
    if vt in ("name", "company"):
        return norm_text(str(pred)) == norm_text(str(truth))
    return str(pred).replace(" ", "").upper() == str(truth).replace(" ", "").upper()
