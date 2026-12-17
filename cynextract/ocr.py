"""Document reading: PDF text layer when present, otherwise OCR with
deskew/denoise preprocessing. Output is a geometry-aware `Page` of lines and
cells (not a flat string) so downstream extraction can use layout."""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pytesseract


@dataclass
class Word:
    text: str
    conf: float            # 0-100
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class Cell:
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def conf(self) -> float:
        return float(np.mean([w.conf for w in self.words])) if self.words else 0.0

    @property
    def x0(self): return min(w.x0 for w in self.words)
    @property
    def x1(self): return max(w.x1 for w in self.words)
    @property
    def y0(self): return min(w.y0 for w in self.words)
    @property
    def y1(self): return max(w.y1 for w in self.words)


@dataclass
class Line:
    words: list[Word]
    idx: int = 0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def y0(self): return min(w.y0 for w in self.words)
    @property
    def y1(self): return max(w.y1 for w in self.words)
    @property
    def x0(self): return min(w.x0 for w in self.words)

    def cells(self, gap_factor: float = 1.6) -> list[Cell]:
        """Split a line into column cells wherever the horizontal gap is large
        relative to the text height (label | value columns, table cells)."""
        ws = sorted(self.words, key=lambda w: w.x0)
        h = median([w.y1 - w.y0 for w in ws]) or 10
        cells, cur = [], [ws[0]]
        for a, b in zip(ws, ws[1:]):
            if b.x0 - a.x1 > gap_factor * h:
                cells.append(Cell(cur))
                cur = [b]
            else:
                cur.append(b)
        cells.append(Cell(cur))
        return cells


@dataclass
class Page:
    width: int
    height: int
    lines: list[Line]
    source: str                      # "text-layer" | "ocr"
    image: np.ndarray | None = field(default=None, repr=False)
    ocr_seconds: float = 0.0
    retried: bool = False            # True when the quality-gated second OCR pass was used

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)

    @property
    def mean_conf(self) -> float:
        c = [w.conf for l in self.lines for w in l.words]
        return float(np.mean(c)) if c else 0.0


# ------------------------------------------------------------ preprocessing
def _estimate_skew(binary_inv: np.ndarray, max_deg: float = 6.0) -> float:
    """Projection-profile skew search: the angle whose horizontal projection
    has maximum variance is the angle at which text lines are crisp."""
    small = cv2.resize(binary_inv, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_a = -1.0, 0.0
    for a in np.arange(-max_deg, max_deg + 0.01, 0.25):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_NEAREST)
        v = np.var(r.sum(axis=1))
        if v > best:
            best, best_a = v, a
    return float(best_a)


def preprocess(img: np.ndarray, mode: str = "auto") -> np.ndarray:
    """mode: "none" = grayscale only; "auto" = grayscale + deskew only when the
    page is rotated by more than 3 degrees; "full" = illumination flattening,
    NL-means denoise, Otsu binarisation, deskew (kept for the ablation study).

    Measured on our scan-degradation model (see reports): Tesseract's LSTM
    engine does best on lightly processed grayscale; aggressive binarisation
    or up-scaling *reduces* field recall on poor scans from 0.83 to 0.30-0.44."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if mode == "none":
        return gray
    if mode == "auto":
        bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 31)
        norm = cv2.divide(gray, bg, scale=255)
        _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ang = _estimate_skew(255 - bw)
        if abs(ang) <= 3.0:
            return gray
        M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), ang, 1.0)
        return cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_CUBIC,
                              borderValue=int(np.median(gray)))
    h, w = gray.shape
    if w < 1700:
        gray = cv2.resize(gray, None, fx=1700 / w, fy=1700 / w, interpolation=cv2.INTER_CUBIC)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 31)
    norm = cv2.divide(gray, bg, scale=255)
    den = cv2.fastNlMeansDenoising(cv2.medianBlur(norm, 3), None, h=12, templateWindowSize=5, searchWindowSize=15)
    _, bw = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ang = _estimate_skew(255 - bw)
    if abs(ang) > 0.2:
        M = cv2.getRotationMatrix2D((bw.shape[1] / 2, bw.shape[0] / 2), ang, 1.0)
        bw = cv2.warpAffine(bw, M, (bw.shape[1], bw.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
    return bw


# ------------------------------------------------------------ OCR
RETRY_BELOW = 75.0     # mean word confidence under which the heavy second pass is tried


def ocr_image(img: np.ndarray, preprocessing: str = "adaptive", lang: str = "eng") -> Page:
    """"adaptive" = light preprocessing first; only pages that read badly
    (mean confidence < RETRY_BELOW) get the heavy pipeline. Measured: heavy
    preprocessing hurts good scans but rescues poor ones, so we pay for it
    only where it helps."""
    import time
    if preprocessing == "adaptive":
        first = ocr_image(img, "auto", lang)
        if first.mean_conf >= RETRY_BELOW:
            return first
        second = ocr_image(img, "full", lang)
        second.ocr_seconds += first.ocr_seconds
        second.retried = True
        return second
    t0 = time.time()
    proc = preprocess(img, preprocessing)
    d = pytesseract.image_to_data(proc, lang=lang, config="--psm 6 --oem 1",
                                  output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[Word]] = {}
    for i, t in enumerate(d["text"]):
        t = t.strip()
        conf = float(d["conf"][i])
        if not t or conf < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        groups.setdefault(key, []).append(
            Word(t, conf, d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i]))
    lines = [Line(ws) for ws in groups.values()]
    lines.sort(key=lambda l: (round(l.y0 / 8), l.x0))
    for i, l in enumerate(lines):
        l.idx = i
    return Page(proc.shape[1], proc.shape[0], lines, "ocr", image=proc, ocr_seconds=time.time() - t0)


def _digital_page(pdf_path: str) -> Page | None:
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        pg = pdf.pages[0]
        words = pg.extract_words(use_text_flow=False, keep_blank_chars=False)
        if len(words) < 15:
            return None
        sc = 200 / 72                                          # match 200 dpi raster coordinates
        W = [Word(w["text"], 100.0, w["x0"] * sc, w["top"] * sc, w["x1"] * sc, w["bottom"] * sc) for w in words]
        W.sort(key=lambda w: (w.y0, w.x0))
        rows: list[list[Word]] = []
        for w in W:
            if rows and abs(((w.y0 + w.y1) / 2) - ((rows[-1][0].y0 + rows[-1][0].y1) / 2)) < 0.5 * (w.y1 - w.y0):
                rows[-1].append(w)
            else:
                rows.append([w])
        lines = [Line(sorted(r, key=lambda x: x.x0), i) for i, r in enumerate(rows)]
        return Page(int(pg.width * sc), int(pg.height * sc), lines, "text-layer")


def read_document(path: str | Path, preprocessing: str = "adaptive", prefer_text_layer: bool = True) -> Page:
    path = str(path)
    if path.lower().endswith(".pdf"):
        if prefer_text_layer:
            p = _digital_page(path)
            if p is not None:
                return p
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "p")
            subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", path, out], check=True)
            img = cv2.imread(out + ".png")
        return ocr_image(img, preprocessing)
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return ocr_image(img, preprocessing)
