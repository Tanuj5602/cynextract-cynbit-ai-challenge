"""Deterministic validators and normalisers.

These are the cheapest and strongest source of confidence in the pipeline:
a value that satisfies a checksum is overwhelmingly likely to be right, and a
value that violates one is almost certainly an OCR/reading error.
"""
from __future__ import annotations

import itertools
import re
from datetime import date
from typing import Callable, Optional

from dateutil import parser as dateparser

# --------------------------------------------------------------------------
# Verhoeff checksum (used by 12-digit national ID numbers)
# --------------------------------------------------------------------------
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    if not num.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


# --------------------------------------------------------------------------
# GSTIN (15 chars, mod-36 check character)
# --------------------------------------------------------------------------
_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        v = _GST_CHARS.index(ch) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def gstin_valid(g: str) -> bool:
    g = g.strip().upper()
    return bool(_GSTIN_RE.match(g)) and gstin_check_char(g[:14]) == g[14]


# --------------------------------------------------------------------------
# OCR confusion repair guided by a checksum
# --------------------------------------------------------------------------
# characters an OCR engine commonly mistakes for one another
CONFUSIONS = {
    "0": "OQDU", "1": "IL|l7", "2": "Z", "5": "S", "6": "G", "8": "B", "9": "g",
    "O": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "D": "0",
    "U": "0", "Q": "0",
}


def repair_with_checksum(s: str, is_valid: Callable[[str], bool],
                         max_edits: int = 2) -> Optional[str]:
    """Find the unique string within `max_edits` confusable substitutions that
    satisfies the checksum. Returns None if none or more than one candidate
    exists (ambiguity is treated as failure, never guessed)."""
    if is_valid(s):
        return s
    positions = [i for i, ch in enumerate(s) if ch in CONFUSIONS]
    found = set()
    for k in range(1, max_edits + 1):
        for pos in itertools.combinations(positions, k):
            alts = [CONFUSIONS[s[p]] for p in pos]
            for combo in itertools.product(*alts):
                t = list(s)
                for p, ch in zip(pos, combo):
                    t[p] = ch
                t = "".join(t)
                if is_valid(t):
                    found.add(t)
        if found:
            break
    return found.pop() if len(found) == 1 else None


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------
_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|" \
          r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_RE = re.compile(
    r"(?:\b\d{1,2}\s?[/\-.]\s?\d{1,2}\s?[/\-.]\s?\d{2,4}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{4}}\b"
    rf"|\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b)",
    re.IGNORECASE,
)


def parse_date(s: str) -> Optional[str]:
    s = s.strip().strip(".,;:")
    if not s:
        return None
    # common OCR slips inside numeric dates
    if re.fullmatch(r"[0-9OolI/\-. ]+", s):
        s = s.translate(str.maketrans("OolI", "0011"))
    try:
        d = dateparser.parse(s, dayfirst=True, fuzzy=False)
    except (ValueError, OverflowError, TypeError):
        return None
    if d is None or not (1930 <= d.year <= 2100):
        return None
    return d.date().isoformat()


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------
MONEY_RE = re.compile(r"(?:(?:Rs\.?|INR|₹)\s*)?(\d(?:[\d,.]*\d)?)(?:\s*/-)?", re.IGNORECASE)


def _to_number(tok: str) -> Optional[float]:
    """Parse an amount where OCR may have swapped ',' and '.'.
    Real decimals have 1-2 digits after the last separator; thousands groups
    have exactly 3, so '32.500' is 32,500 but '1,18,000.50' is 118000.5."""
    tok = tok.strip(".,")
    seps = [m.start() for m in re.finditer(r"[.,]", tok)]
    if not seps:
        return float(tok)
    last = seps[-1]
    tail = tok[last + 1:]
    head = re.sub(r"[.,]", "", tok[:last])
    if len(tail) == 3:
        return float(head + tail)
    if 1 <= len(tail) <= 2:
        return float(head + "." + tail)
    return None


def parse_money(s: str) -> Optional[float]:
    s = s.replace(" ,", ",").replace(", ", ",")
    if re.fullmatch(r"\s*(?:Rs\.?|INR|₹)?\s*[\d,. ]+?(?:/-)?[.,\s'’\"]*", s, re.IGNORECASE):
        s = re.sub(r"(?<=[\d,.]) +(?=[\d,.])", "", s)           # OCR often inserts a space inside a number
    for m in MONEY_RE.finditer(s):
        if s[m.end():m.end() + 2].lstrip().startswith("%"):
            continue
        before = s[:m.start(1)].rstrip(". ")[-1:]
        has_cur = bool(re.search(r"(?:rs|inr|₹)$", s[:m.start(1)].rstrip(". ").lower()))
        if (not has_cur and before.isalpha()) or s[m.end(1):m.end(1) + 1].isalpha():
            continue                                  # digits glued to letters = OCR garbage, not an amount
        try:
            v = _to_number(m.group(1))
        except ValueError:
            continue
        if v is not None and v > 0:
            return v
    return None


# --------------------------------------------------------------------------
# Names / text normalisation
# --------------------------------------------------------------------------
_TITLES = r"^(?:mr|mrs|ms|miss|shri|smt|sri|dr|m/s|mx)\b\.?\s*"


def clean_name(s: str) -> str:
    s = re.sub(r"^[^A-Za-z]+", "", s)
    s = re.split(r"\s*[,(]|\s+(?:s/o|d/o|w/o|c/o|aged|residing|resident|r/o|hereinafter|having)\b",
                 s, maxsplit=1, flags=re.IGNORECASE)[0]
    s = re.sub(_TITLES, "", s.strip(), flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z .'\-]", "", s)
    return re.sub(r"\s+", " ", s).strip(" .-'")


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def money_close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.51


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    import calendar
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)
