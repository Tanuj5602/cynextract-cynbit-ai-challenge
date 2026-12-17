"""End-to-end pipeline:  read -> classify -> extract -> constrain -> calibrate -> route."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from . import constraints
from .calibrate import Calibrator, featurize
from .classify import DocClassifier
from .extract import Candidate, Resolved, generate_candidates, parse_value, resolve
from .llm import is_grounded
from .ocr import Page, read_document
from .pii import mask_value
from .schemas import SCHEMAS, spec

AUTO, REVIEW, MISSING = "auto", "review", "missing"


@dataclass
class FieldResult:
    name: str
    value: Any = None
    confidence: float = 0.0
    status: str = MISSING
    sources: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    bbox: Optional[tuple[int, int, int, int]] = None
    suggestion: Any = None                       # LLM / runner-up value shown to the reviewer
    raw: str = ""


@dataclass
class DocResult:
    doc_type: str
    doc_type_conf: float
    fields: dict[str, FieldResult]
    checks: list[dict]
    source: str
    ocr_conf: float
    seconds: float
    page: Optional[Page] = field(default=None, repr=False)

    @property
    def straight_through(self) -> bool:
        req = {f.name for f in SCHEMAS[self.doc_type] if f.required}
        return all(self.fields[n].status == AUTO for n in req) and all(c["ok"] for c in self.checks)

    def to_dict(self, mask_pii: bool = True) -> dict:
        return {
            "doc_type": self.doc_type, "doc_type_confidence": round(self.doc_type_conf, 3),
            "straight_through": self.straight_through, "read_via": self.source,
            "mean_ocr_confidence": round(self.ocr_conf, 1), "seconds": round(self.seconds, 2),
            "fields": {k: {"value": mask_value(k, v.value) if mask_pii else v.value,
                           "confidence": round(v.confidence, 3), "status": v.status,
                           "sources": v.sources, "issues": v.issues,
                           **({"suggestion": v.suggestion} if v.suggestion is not None else {})}
                       for k, v in self.fields.items()},
            "checks": self.checks,
        }


def _bbox(words) -> Optional[tuple[int, int, int, int]]:
    if not words:
        return None
    return (int(min(w.x0 for w in words)), int(min(w.y0 for w in words)),
            int(max(w.x1 for w in words)), int(max(w.y1 for w in words)))


class Pipeline:
    def __init__(self, calibrator: Optional[Calibrator] = None, classifier: Optional[DocClassifier] = None,
                 llm_fn: Optional[Callable] = None, ocr_mode: str = "adaptive", threshold: Optional[float] = None):
        self.cal, self.clf, self.llm_fn = calibrator, classifier, llm_fn
        self.ocr_mode = ocr_mode
        self.threshold = threshold if threshold is not None else (calibrator.threshold if calibrator else 0.9)

    # -- stage 1: evidence (also used to build the confidence-model training set)
    def analyze(self, page: Page, doc_type: str, methods: Optional[set] = None, constrain: bool = True):
        cands = generate_candidates(page, doc_type, methods)
        res = {k: resolve(v, k) for k, v in cands.items()}
        if constrain:
            checks, xf = constraints.apply(doc_type, res)
        else:
            checks, xf = [], {k: -1 for k in res}
        return res, checks, xf

    def features(self, doc_type: str, res, xf, page: Page) -> dict[str, np.ndarray]:
        return {k: featurize(doc_type, r, xf[k], page.source, page.mean_conf)
                for k, r in res.items() if r.best is not None}

    # -- full run
    def process_page(self, page: Page, doc_type: Optional[str] = None) -> DocResult:
        t0 = time.time()
        dtc = 1.0
        if doc_type is None:
            if self.clf is None:
                raise ValueError("doc_type or classifier required")
            doc_type, dtc = self.clf.predict(page.text)
        res, checks, xf = self.analyze(page, doc_type)
        feats = self.features(doc_type, res, xf, page)
        out: dict[str, FieldResult] = {}
        for spec_ in SCHEMAS[doc_type]:
            r = res[spec_.name]
            fr = FieldResult(spec_.name)
            if r.best is None:
                fr.issues.append("not found")
            else:
                p = self.cal.predict(feats[spec_.name]) if self.cal else 0.0
                fr.value, fr.raw, fr.confidence = r.best.value, r.best.raw, p
                fr.sources = sorted(r.methods)
                fr.bbox = _bbox(r.best.words)
                fr.status = AUTO if (self.cal and p >= self.threshold) else REVIEW
                gates = list(r.best.flags)
                if xf[spec_.name] == 0:
                    gates.append("business-rule check failed")
                if r.best.checksum is False:
                    gates.append("checksum failed")
                if gates:                                   # hard rules override the learned score
                    fr.status = REVIEW
                    fr.issues += [f"gate: {g}" for g in gates]
                if r.best.repaired:
                    fr.issues.append("checksum-guided OCR repair applied")
                if r.best.ocr_conf < 0.7:
                    fr.issues.append("low OCR confidence")
                if len(r.methods) == 1:
                    fr.issues.append("single evidence source")
                if r.alternatives:
                    fr.issues.append("competing candidates")
                    fr.suggestion = r.alternatives[0][0].value
                if xf[spec_.name] == 0:
                    fr.issues.append("cross-field check failed")
            out[spec_.name] = fr
        result = DocResult(doc_type, dtc, out, checks, page.source, page.mean_conf, 0.0, page)
        if self.llm_fn is not None:
            self._escalate(result, res, page)
        result.seconds = time.time() - t0
        return result

    def process(self, path, doc_type: Optional[str] = None) -> DocResult:
        t0 = time.time()
        page = read_document(path, preprocessing=self.ocr_mode)
        r = self.process_page(page, doc_type)
        r.seconds = time.time() - t0
        return r

    # -- tier 2
    def _escalate(self, result: DocResult, res: dict[str, Resolved], page: Page):
        todo = [n for n, f in result.fields.items() if f.status != AUTO]
        if not todo:
            return
        try:
            got = self.llm_fn(result.doc_type, page.text, todo)
        except Exception as e:                                     # network/API failure must never break the pipeline
            result.checks.append({"name": "llm_tier", "ok": True, "detail": f"skipped: {type(e).__name__}"})
            return
        for n in todo:
            raw = got.get(n)
            if raw in (None, "", "null") or not is_grounded(str(raw), page.text):
                continue
            c = parse_value(spec(result.doc_type, n).vtype, str(raw), [])
            if c is None:
                continue
            fr = result.fields[n]
            agrees = any(x.key == c.key for x in (res[n].group + [y for g in res[n].alternatives for y in g]))
            if agrees and (c.checksum is None or c.checksum):
                fr.value, fr.status = c.value, AUTO
                fr.confidence = max(fr.confidence, self.threshold)
                fr.sources = sorted(set(fr.sources) | {"llm"})
                fr.issues.append("confirmed by LLM tier (independent agreement)")
            else:
                fr.suggestion = c.value
                fr.issues.append("LLM suggestion pre-filled for reviewer (not auto-approved)")
