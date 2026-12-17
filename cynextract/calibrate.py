"""Learned confidence model.

A raw OCR confidence says how sure the *engine* is about glyphs. What the
business needs is P(field is correct). We train a small logistic regression
on evidence features (agreement between methods, checksum, arithmetic
cross-check, margin to the runner-up, OCR confidence ...) using a labelled dev
split, then pick the auto-approve threshold on that same split so that
auto-approved fields meet a target precision. Everything below the threshold
goes to a human (or the LLM tier)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .extract import Resolved
from .schemas import spec

FEATURES = ["ocr_conf", "ocr_min", "n_methods", "has_kv", "has_prose", "has_ctx", "has_pattern", "is_derived",
            "label_score", "ctx_score", "margin", "checksum_app", "checksum_ok", "repaired",
            "xf_app", "xf_ok", "is_digital", "is_text_type", "n_groups", "page_conf"]


def featurize(doc_type: str, r: Resolved, xf: int, source: str, page_conf: float) -> np.ndarray:
    c = r.best
    vias = r.methods
    vt = spec(doc_type, r.field).vtype
    return np.array([
        c.ocr_conf,
        c.ocr_min,
        min(len(vias), 4) / 4,
        "kv" in vias, "prose" in vias, "context" in vias, "pattern" in vias, "derived" in vias,
        max((x.label_score for x in r.group), default=0.0),
        min(max((x.ctx_score for x in r.group), default=0.0), 3.0) / 3,
        min(r.margin, 5.0) / 5,
        c.checksum is not None, bool(c.checksum), c.repaired,
        xf != -1, xf == 1,
        source == "text-layer",
        vt in ("name", "address", "company"),
        min(1 + len(r.alternatives), 4) / 4,
        page_conf / 100,
    ], dtype=float)


class Calibrator:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        self.fitted = False
        self.threshold = 0.9

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Calibrator":
        self.model.fit(X, y)
        self.fitted = True
        return self

    def predict(self, x: np.ndarray) -> float:
        if not self.fitted:                         # conservative fallback before training
            return float(0.5 * x[0] + 0.1 * x[1] * 4)
        return float(self.model.predict_proba(x.reshape(1, -1))[0, 1])

    def predict_many(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def choose_threshold(self, p: np.ndarray, y: np.ndarray, target_precision: float = 0.99) -> float:
        """Lowest threshold whose auto-approved set has precision >= target
        (maximises automation subject to a quality constraint)."""
        order = np.argsort(-p)
        ps, ys = p[order], y[order]
        cum = np.cumsum(ys) / (np.arange(len(ys)) + 1)
        ok = np.where(cum >= target_precision)[0]
        if len(ok) == 0:
            self.threshold = 0.999
        else:
            k = ok.max()
            self.threshold = float(max(ps[k] - 1e-9, 0.5))
        return self.threshold

    def save(self, path: str | Path):
        import joblib
        joblib.dump({"model": self.model, "threshold": self.threshold, "features": FEATURES}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        import joblib
        d = joblib.load(path)
        c = cls()
        c.model, c.threshold, c.fitted = d["model"], d["threshold"], True
        return c


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece, n = 0.0, len(p)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            ece += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(ece)
