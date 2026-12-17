"""Tier-1 extractor: fast, CPU-only, layout-agnostic, and *explainable*.

For every field we generate candidates by several independent methods and
keep the evidence for each:

  kv       label-anchored key/value (same cell, next cell, or next line)
  prose    clause patterns for running text ("between X ... and Y")
  context  typed-value mining (dates / amounts / IDs) scored by nearby keywords
  pattern  structure-only evidence (checksummed IDs, company suffix at top)
  derived  arithmetic inference (e.g. total - tax)

Agreement between independent methods and validator success become features
of the learned confidence model (calibrate.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from rapidfuzz import fuzz, process

from .ocr import Cell, Line, Page, Word
from .schemas import DISTRACTOR_LABELS, SCHEMAS, FieldSpec
from .validators import (CONFUSIONS, DATE_RE, MONEY_RE, clean_name, gstin_valid, norm_text,
                         parse_date, parse_money, repair_with_checksum, verhoeff_valid)

COMPANY_SUFFIX = re.compile(r"\b(pvt|ltd|llp|co\.?|traders|enterprises|solutions|industries|services|"
                            r"associates|infotech|logistics)\b", re.IGNORECASE)
STOP_VALUES = {"tenant", "landlord", "lessor", "lessee", "signature", "owner", "witness", "date", "name"}


@dataclass
class Candidate:
    field: str
    value: Any
    raw: str
    via: str
    label_score: float = 0.0
    ctx_score: float = 0.0
    ocr_conf: float = 1.0
    ocr_min: float = 1.0                 # weakest word in the value (one bad glyph = one bad field)
    flags: list = field(default_factory=list)   # hard-review gates (never auto-approved)
    checksum: Optional[bool] = None      # None = no checksum applicable
    repaired: bool = False
    line_idx: int = -1
    words: list[Word] = field(default_factory=list, repr=False)

    @property
    def key(self):
        return self.value if not isinstance(self.value, str) else norm_text(self.value)

    @property
    def prior(self) -> float:
        base = {"kv": 3.0 + self.label_score, "prose": 2.6, "pattern": 2.0,
                "context": min(self.ctx_score, 3.0), "derived": 1.0}[self.via]
        if self.checksum:
            base += 1.5
        return base


# ----------------------------------------------------------------- helpers
def all_labels(doc_type: str) -> list[str]:
    labs = [l for f in SCHEMAS[doc_type] for l in f.labels]
    return [l.lower() for l in labs] + list(DISTRACTOR_LABELS)


def looks_like_label(text: str, labels: list[str]) -> bool:
    t = text.lower().strip(" :.-#")
    if not t or t in STOP_VALUES:
        return True
    return process.extractOne(t, labels, scorer=fuzz.ratio, score_cutoff=88) is not None


def match_label(cell: Cell, spec: FieldSpec) -> Optional[tuple[float, int]]:
    """Return (score, n_label_tokens) if the *start* of the cell fuzzily matches
    one of the field's label synonyms."""
    toks = [w.text for w in cell.words]
    best = None
    for syn in spec.labels:
        k = len(syn.split())
        if len(toks) < k:
            continue
        pref = " ".join(toks[:k]).lower().rstrip(":.-")
        sc = fuzz.ratio(syn.lower(), pref) / 100
        if sc >= 0.86 and (len(syn) > 3 or sc == 1.0):
            key = sc + 0.05 * k
            if best is None or key > best[0]:
                best = (key, sc, k)
    return (best[1], best[2]) if best else None


def _mean_conf(words: list[Word]) -> float:
    return sum(w.conf for w in words) / len(words) / 100 if words else 0.0


def _strip_lead(s: str) -> str:
    return re.sub(r"^[\s:\-–=]+", "", s)


# ------------------------------------------------------------ value parsing
def parse_value(vtype: str, raw: str, words: list[Word]) -> Optional[Candidate]:
    """Turn raw text into a typed value; returns a partially filled Candidate
    (field/via set by caller) or None if it is not a valid instance of vtype."""
    raw = raw.strip()
    if not raw:
        return None
    c = Candidate("", None, raw, "kv", words=words, ocr_conf=_mean_conf(words) or 1.0,
                  ocr_min=(min(w.conf for w in words) / 100) if words else 1.0)
    if vtype == "date":
        m = DATE_RE.search(raw)
        d = parse_date(m.group(0)) if m else parse_date(raw.split("  ")[0])
        if not d:
            return None
        c.value = d
    elif vtype == "money":
        v = parse_money(raw)
        if v is None:
            return None
        c.value = v
    elif vtype == "name":
        n = clean_name(raw)
        toks = n.split()
        if not toks or len(n) < 3 or n.lower() in STOP_VALUES or any(t.lower() in STOP_VALUES for t in toks):
            return None
        c.value = n
    elif vtype == "company":
        n = re.sub(r"^[\s:\-–]+", "", raw)
        toks = n.split()
        while toks and len(toks[-1]) <= 2 and toks[-1].islower():     # trailing OCR specks
            toks.pop()
        n = " ".join(toks).strip(" ,;")
        if len(n) < 4 or n.lower() in STOP_VALUES or re.search(r"gstin|:|@", n, re.IGNORECASE) \
                or sum(ch.isdigit() for ch in n) > 0.25 * len(n):
            return None
        known = {"pvt", "ltd", "llp", "co", "traders", "enterprises", "solutions", "industries", "services",
                 "associates", "infotech", "logistics", "india", "&"}
        for tok in n.split()[-3:]:
            t = re.sub(r"[^a-z&]", "", tok.lower())
            if (len(t) == 1 and t != "&") or (t and t not in known and
                                              process.extractOne(t, known, scorer=fuzz.ratio, score_cutoff=66)
                                              and len(t) <= 4):
                c.flags.append("company name token looks misread")
                break
        c.value = n
    elif vtype == "address":
        a = re.sub(r"^(?:situated|located)?\s*(?:at)?\s*", "", _strip_lead(raw), flags=re.IGNORECASE).strip(" ,;.")
        if len(a) < 12 or not re.search(r"\d", a):
            return None
        if re.search(r"\b(shall|tenant|landlord|agreement|pay|notice|month)\b", a, re.IGNORECASE) or \
                not (re.search(r"\b\d{6}\b", a) or a.count(",") >= 3):
            return None                                   # looks like a clause, not an address
        c.value = a
    elif vtype == "gender":
        m = re.search(r"\b(male|female|m|f|other)\b", raw, re.IGNORECASE)
        if not m:
            return None
        g = m.group(1).lower()
        c.value = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}.get(g, "Other")
    elif vtype == "id12":
        got = _id12_from(raw)
        if got is None:
            return None
        c.value, c.checksum, c.repaired = got
    elif vtype == "gstin":
        got = _gstin_from(raw)
        if got is None:
            return None
        c.value, c.checksum, c.repaired = got
    elif vtype == "code":
        m = re.search(r"[A-Za-z0-9][A-Za-z0-9/\-#]{3,24}", raw.replace(" ", ""))
        if not m or not re.search(r"\d", m.group(0)):
            return None
        c.value = m.group(0)
    else:
        return None
    return c


_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1", "L": "1", "|": "1",
                            "Z": "2", "S": "5", "B": "8", "G": "6", "g": "9"})


def _id12_from(raw: str):
    comp = re.sub(r"[\s\-]", "", raw)
    if len(comp) != 12:
        return None
    if not all(ch.isdigit() or ch in CONFUSIONS for ch in comp):
        return None
    fixed = comp.translate(_DIGIT_FIX)
    if not fixed.isdigit():
        return None
    if verhoeff_valid(fixed):
        return fixed, True, fixed != comp
    rep = repair_with_checksum(fixed, verhoeff_valid, max_edits=2)
    if rep:
        return rep, True, True
    return fixed, False, False


def _gstin_from(raw: str):
    comp = re.sub(r"[^0-9A-Za-z]", "", raw).upper()
    if len(comp) != 15:
        return None
    if gstin_valid(comp):
        return comp, True, False
    rep = repair_with_checksum(comp, gstin_valid, max_edits=2)
    if rep:
        return rep, True, True
    return comp, False, False


# -------------------------------------------------------------- kv method
def kv_candidates(page: Page, doc_type: str, spec: FieldSpec, cells_by_line: list[list[Cell]]) -> list[Candidate]:
    labels = all_labels(doc_type)
    out: list[Candidate] = []
    for li, cells in enumerate(cells_by_line):
        for ci, cell in enumerate(cells):
            m = match_label(cell, spec)
            if not m:
                continue
            score, k = m
            rem_words = cell.words[k:]
            rem = _strip_lead(" ".join(w.text for w in rem_words))
            options = []                                        # (words, raw, line index of the value)
            if rem.strip():
                options.append((rem_words, rem, li))
            if ci + 1 < len(cells):                             # next cell (two-column layout)
                options.append((cells[ci + 1].words, cells[ci + 1].text, li))
            if li + 1 < len(cells_by_line):                     # next line (stacked layout)
                cur, nl = page.lines[li], page.lines[li + 1]
                if nl.y0 - cur.y1 < 3.5 * (cur.y1 - cur.y0) and ci == 0:
                    options.append((cells_by_line[li + 1][0].words, cells_by_line[li + 1][0].text, li + 1))
            cand = None
            for words, raw, vl in options:
                if looks_like_label(raw, labels):
                    continue
                if spec.vtype == "address":                     # wrapped address lines
                    x0 = min(w.x0 for w in words)
                    for lj in range(vl + 1, min(vl + 3, len(cells_by_line))):
                        c0 = cells_by_line[lj][0]
                        if re.match(r"^\d+\s?[.)]\s", c0.text) or len(raw) > 130:      # numbered clause = new paragraph
                            break
                        if looks_like_label(c0.text, labels) or re.match(r"^[\w ./#'\-]{1,28}:", c0.text) \
                                or match_any_label(c0, doc_type):
                            break
                        if len(cells_by_line[lj]) > 1 and c0.x0 < x0 - 20:
                            break
                        words = words + c0.words
                        raw += " " + c0.text
                cand = parse_value(spec.vtype, raw, words)
                if cand is not None:
                    break
            if cand is None:
                continue
            cand.field, cand.via, cand.label_score, cand.line_idx = spec.name, "kv", score, li
            out.append(cand)
    return out


def match_any_label(cell: Cell, doc_type: str) -> bool:
    for f in SCHEMAS[doc_type]:
        if match_label(cell, f):
            return True
    t = cell.text.lower()
    return any(t.startswith(d) for d in DISTRACTOR_LABELS)


# ----------------------------------------------------------- prose method
_PROSE = {
    "landlord_name": [r"between\s+(?P<v>.{3,70}?)\s*,\s*(?:residing|resident|r/o|having)"],
    "tenant_name": [r"(?:landlord|lessor)\W{0,4}\s*and\s+(?P<v>.{3,70}?)\s*,\s*(?:residing|resident|r/o|having)"],
    "property_address": [r"(?:premises|property|flat|house)\s+(?:situated|located)\s+at\s+(?P<v>.+?)\s+and\s+has\s+agreed",
                         r"(?:premises|property)\s+(?:situated|located)\s+at\s+(?P<v>.+?)(?:\.\s|$)"],
}


def prose_candidates(page: Page, doc_type: str, spec: FieldSpec) -> list[Candidate]:
    pats = _PROSE.get(spec.name)
    if not pats:
        return []
    text = " ".join(l.text for l in page.lines)
    out = []
    for p in pats:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            raw = m.group("v")
            words = [w for l in page.lines for w in l.words if w.text in raw.split()]
            c = parse_value(spec.vtype, raw, words)
            if c:
                c.field, c.via = spec.name, "prose"
                out.append(c)
                break
    return out


# ------------------------------------------------------- context mining
def _mentions(line_text: str, vtype: str):
    """All typed mentions in a line as (start, end, text)."""
    spans = []
    if vtype == "date":
        spans = [(m.start(), m.end(), m.group(0)) for m in DATE_RE.finditer(line_text)]
    elif vtype == "money":
        dspans = [(m.start(), m.end()) for m in DATE_RE.finditer(line_text)]
        for m in MONEY_RE.finditer(line_text):
            if any(a <= m.start() < b for a, b in dspans):
                continue
            s = m.group(0)
            digits = re.sub(r"[,.]", "", m.group(1)) if len(re.split(r"[.,]", m.group(1))[-1]) == 3 else m.group(1).replace(",", "")
            nxt = line_text[m.end():m.end() + 2]
            has_marker = bool(re.match(r"\s*(?:Rs|INR|₹)", s, re.IGNORECASE)) or "," in m.group(1) \
                or "." in m.group(1) or "/-" in s
            if nxt.lstrip().startswith("%") or len(digits.split(".")[0]) > 10:
                continue
            ns, ne = m.start(1), m.end(1)
            glued_before = line_text[max(ns - 1, 0):ns].isalpha()
            glued_after = line_text[ne:ne + 1].isalpha()
            if glued_before or glued_after:
                continue
            val = parse_money(tok := s)
            if val is None or val < 100 or (not has_marker and len(digits.split(".")[0]) < 4):
                continue
            spans.append((m.start(), m.end(), s))
    return spans


def _ctx_score(spec: FieldSpec, before: str, prev_line: str, after: str) -> float:
    b, p, a = before.lower()[-48:], prev_line.lower()[-40:], after.lower()[:24]
    sc = 0.0
    for kw in spec.pos:
        w = 1.0 + (0.5 if " " in kw else 0)
        if kw in b:
            sc += w
        elif kw in p:
            sc += 0.6 * w
        elif kw in a:
            sc += 0.25 * w
    for kw in spec.neg:
        if kw in b:
            sc -= 1.5
        elif kw in p:
            sc -= 0.9
    return sc


def context_candidates(page: Page, doc_type: str, spec: FieldSpec) -> list[Candidate]:
    if spec.vtype not in ("date", "money"):
        return []
    out = []
    for li, line in enumerate(page.lines):
        text = line.text
        spans = _mentions(text, spec.vtype)
        prev_end = 0
        prev_line = page.lines[li - 1].text if li else ""
        for (s, e, tok) in spans:
            before = text[prev_end:s]
            prev_end = e
            after = text[e:]
            sc = _ctx_score(spec, before, prev_line if not before.strip() else "", after)
            if sc <= 0:
                continue
            cand = parse_value(spec.vtype, tok, [w for w in line.words if w.text in tok.split()])
            if cand is None:
                continue
            cand.field, cand.via, cand.ctx_score, cand.line_idx = spec.name, "context", sc, li
            out.append(cand)
    return out


# ------------------------------------------------------ pattern method
def pattern_candidates(page: Page, doc_type: str, spec: FieldSpec,
                       cells_by_line: list[list[Cell]]) -> list[Candidate]:
    out: list[Candidate] = []
    if spec.vtype in ("id12", "gstin"):
        want = 12 if spec.vtype == "id12" else 15
        for li, cells in enumerate(cells_by_line):
            for cell in cells:
                chunks = [cell.text] + [c for c in re.split(r"[:]", cell.text) if c.strip()][1:]
                for ch in chunks:
                    comp = re.sub(r"[\s\-]", "", ch) if spec.vtype == "id12" else re.sub(r"[^0-9A-Za-z]", "", ch)
                    if len(comp) != want:
                        continue
                    cand = parse_value(spec.vtype, ch, cell.words)
                    if not cand or not cand.checksum:
                        continue                              # only trust checksummed values
                    # context: label text on this line before the chunk, or the previous line
                    before = cell.text[:cell.text.find(ch)] if ch in cell.text else ""
                    prev_line = page.lines[li - 1].text if li else ""
                    line_before = " ".join(c.text for c in cells[:cells.index(cell)]) + " " + before
                    cand.field, cand.via, cand.line_idx = spec.name, "pattern", li
                    cand.ctx_score = _ctx_score(spec, line_before, prev_line if not line_before.strip() else "", "")
                    if cand.ctx_score < (0.0 if spec.vtype == "gstin" else -0.5) + (1e-9 if spec.vtype == "gstin" else 0):
                        continue
                    out.append(cand)
    elif spec.vtype == "company" and spec.name == "vendor_name":
        for li, line in enumerate(page.lines[:6]):
            if re.search(r"invoice|bill to|gstin|date", line.text, re.IGNORECASE):
                if li > 0:
                    break
                continue
            if COMPANY_SUFFIX.search(line.text):
                c = parse_value("company", line.text, line.words)
                if c:
                    c.field, c.via, c.line_idx = spec.name, "pattern", li
                    out.append(c)
                    break
    return out


# ------------------------------------------------------------- resolution
@dataclass
class Resolved:
    field: str
    best: Optional[Candidate]
    group: list[Candidate]               # all candidates agreeing with best
    alternatives: list[list[Candidate]]  # other distinct-value groups, best first
    score: float
    margin: float

    @property
    def methods(self) -> set[str]:
        return {c.via for c in self.group}


def _group_score(g: list[Candidate]) -> float:
    vias = {c.via for c in g}
    s = max(c.prior for c in g) + 0.75 * (len(vias) - 1)
    return s


def resolve(cands: list[Candidate], fname: str) -> Resolved:
    if not cands:
        return Resolved(fname, None, [], [], 0.0, 0.0)
    groups: dict[Any, list[Candidate]] = {}
    for c in cands:
        groups.setdefault(c.key, []).append(c)
    ranked = sorted(groups.values(), key=lambda g: (-_group_score(g), min(c.line_idx for c in g)))
    top = ranked[0]
    best = max(top, key=lambda c: c.prior)
    # prefer the best-supported ocr confidence among agreeing members
    best = Candidate(**{**best.__dict__, "ocr_conf": max(c.ocr_conf for c in top),
                        "ocr_min": max(c.ocr_min for c in top)})
    s0 = _group_score(top)
    s1 = _group_score(ranked[1]) if len(ranked) > 1 else 0.0
    return Resolved(fname, best, top, ranked[1:], s0, s0 - s1)


def generate_candidates(page: Page, doc_type: str, methods: Optional[set] = None) -> dict[str, list[Candidate]]:
    cells_by_line = [l.cells() for l in page.lines]
    out: dict[str, list[Candidate]] = {}
    for spec in SCHEMAS[doc_type]:
        cands = []
        want = lambda m: methods is None or m in methods  # noqa: E731
        if want("kv"):
            cands += kv_candidates(page, doc_type, spec, cells_by_line)
        if want("prose"):
            cands += prose_candidates(page, doc_type, spec)
        if want("context"):
            cands += context_candidates(page, doc_type, spec)
        if want("pattern"):
            cands += pattern_candidates(page, doc_type, spec, cells_by_line)
        if page.source == "text-layer":
            for c in cands:
                c.ocr_conf = c.ocr_min = 1.0
        out[spec.name] = cands
    return out
