"""Cross-field business rules.

Rules do two jobs: (1) *disambiguate* when several candidate values exist
(pick the combination that satisfies the rules), and (2) *verify* the final
answer, which feeds the confidence model as an independent signal.
"""
from __future__ import annotations

import itertools
from datetime import date

from .extract import Candidate, Resolved
from .schemas import INVOICE, RENTAL, IDCARD


def _groups(r: Resolved, k: int = 3):
    gs = []
    if r.best is not None:
        gs.append(r.group)
        gs += r.alternatives[:k - 1]
    return gs


def _score(g):
    from .extract import _group_score
    return _group_score(g)


def _pick(r: Resolved, group: list[Candidate]) -> None:
    from .extract import _group_score
    best = max(group, key=lambda c: c.prior)
    r.best = Candidate(**{**best.__dict__, "ocr_conf": max(c.ocr_conf for c in group),
                          "ocr_min": max(c.ocr_min for c in group)})
    r.group = group
    r.score = _group_score(group)


def _edit_distance(a: str, b: str) -> int:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b)


def _arithmetic_repair(S: Resolved, G: Resolved, T: Resolved):
    """Single-fault repair. If subtotal + tax != total, test each hypothesis
    "field X was misread": X := (the value the other two imply). Accept only
    when (a) the implied value is within 1 digit-edit of what OCR read and
    (b) the repaired triple has a standard GST slab (5/12/18/28 %). If exactly
    one hypothesis survives, repair; otherwise leave the failure for review."""
    cur = {"subtotal": S.best.value, "gst_amount": G.best.value, "total": T.best.value}
    hyps = []
    for name in cur:
        s, g, t = cur["subtotal"], cur["gst_amount"], cur["total"]
        implied = {"subtotal": t - g, "gst_amount": t - s, "total": s + g}[name]
        if implied <= 0:
            continue
        trial = dict(cur, **{name: implied})
        if abs(trial["subtotal"] * 0 + trial["subtotal"] + trial["gst_amount"] - trial["total"]) > 0.5:
            continue
        # GST is computed to the paisa: demand an exact slab match (within rounding), not a loose ratio
        if not any(abs(trial["gst_amount"] - trial["subtotal"] * x) <= 1.0 for x in (0.05, 0.12, 0.18, 0.28)):
            continue
        a, b = f"{cur[name]:.0f}", f"{implied:.0f}"
        if _edit_distance(a, b) <= 1:
            hyps.append((name, implied))
    if len(hyps) != 1:
        return None
    name, v = hyps[0]
    r = {"subtotal": S, "gst_amount": G, "total": T}[name]
    old = r.best
    c = Candidate(name, round(v, 2), f"{v:.2f}", "derived", ocr_conf=old.ocr_conf, ocr_min=old.ocr_min)
    c.repaired = True
    r.best, r.group, r.alternatives, r.score = c, [c], [], c.prior
    return f"{name} OCR read {old.value:g}; repaired to {v:g} (arithmetic + GST slab agree)"


def _iso(s: str) -> date:
    return date.fromisoformat(s)


def apply(doc_type: str, res: dict[str, Resolved]) -> tuple[list[dict], dict[str, int]]:
    """Mutates `res` where a constraint resolves an ambiguity.
    Returns (document-level checks, per-field cross-check flag 1/0/-1)."""
    xf = {k: -1 for k in res}
    checks: list[dict] = []

    if doc_type == INVOICE:
        names = ["subtotal", "gst_amount", "total"]
        S, G, T = (res[n] for n in names)
        have = [r.best is not None for r in (S, G, T)]
        if sum(have) == 2:                                         # derive the missing one
            if not have[0]:
                v, src = T.best.value - G.best.value, (T.best, G.best)
            elif not have[1]:
                v, src = T.best.value - S.best.value, (T.best, S.best)
            else:
                v, src = S.best.value + G.best.value, (S.best, G.best)
            missing = res[names[have.index(False)]]
            if v > 0:
                c = Candidate(missing.field, round(v, 2), f"{v:.2f}", "derived",
                              ocr_conf=min(s.ocr_conf for s in src))
                missing.best, missing.group, missing.alternatives = c, [c], []
                missing.score, missing.margin = c.prior, 1.0
                have = [True, True, True]
                checks.append({"name": "derived_amount", "ok": True,
                               "detail": f"{missing.field} inferred from the other two amounts"})
        if all(have):
            options = [_groups(r) for r in (S, G, T)]
            best_combo, best_sc = None, -1e9
            for combo in itertools.product(*options):
                s, g, t = (max(x, key=lambda c: c.prior).value for x in combo)
                if abs(s + g - t) <= 0.5:
                    sc = sum(_score(x) for x in combo)
                    if sc > best_sc:
                        best_combo, best_sc = combo, sc
            if best_combo is not None:
                for r, grp in zip((S, G, T), best_combo):
                    if grp is not r.group:
                        _pick(r, grp)
                        checks.append({"name": "arithmetic_resolution", "ok": True,
                                       "detail": f"{r.field} chosen so that subtotal + tax = total"})
                for n in names:
                    xf[n] = 1
                ratio = res["gst_amount"].best.value / max(res["subtotal"].best.value, 1)
                plaus = any(abs(ratio - x) < 0.01 for x in (0.05, 0.12, 0.18, 0.28))
                checks.append({"name": "subtotal+tax=total", "ok": True, "detail": "arithmetic consistent"})
                checks.append({"name": "gst_rate_plausible", "ok": plaus, "detail": f"effective rate {ratio:.1%}"})
            else:
                fixed = _arithmetic_repair(S, G, T)
                if fixed:
                    checks.append({"name": "arithmetic_repair", "ok": True, "detail": fixed})
                    for n in names:
                        xf[n] = 1
                else:
                    for n in names:
                        xf[n] = 0
                    checks.append({"name": "subtotal+tax=total", "ok": False,
                                   "detail": "no combination of candidates is arithmetically consistent"})

    elif doc_type == RENTAL:
        dn = ["agreement_date", "start_date", "end_date"]
        D = [res[n] for n in dn]
        if all(r.best is not None for r in D):
            best_combo, best_sc = None, -1e9
            for combo in itertools.product(*[_groups(r) for r in D]):
                a, s, e = (_iso(max(x, key=lambda c: c.prior).value) for x in combo)
                if a <= s and (s - a).days <= 90 and e > s and 150 <= (e - s).days <= 1900:
                    sc = sum(_score(x) for x in combo)
                    if sc > best_sc:
                        best_combo, best_sc = combo, sc
            if best_combo is not None:
                for r, grp in zip(D, best_combo):
                    if grp is not r.group:
                        _pick(r, grp)
                        checks.append({"name": "date_order_resolution", "ok": True,
                                       "detail": f"{r.field} chosen to satisfy agreement <= start < end"})
                for n in dn:
                    xf[n] = 1
                checks.append({"name": "agreement<=start<end", "ok": True, "detail": "dates consistent"})
            else:
                for n in dn:
                    xf[n] = 0
                checks.append({"name": "agreement<=start<end", "ok": False,
                               "detail": "dates are not in a plausible order / term length"})
        R, Dp = res["monthly_rent"], res["security_deposit"]
        if R.best is not None and Dp.best is not None:
            ratio = Dp.best.value / R.best.value
            ok = 500 <= R.best.value <= 1_000_000 and 0.5 <= ratio <= 12
            xf["monthly_rent"] = xf["security_deposit"] = int(ok)
            checks.append({"name": "deposit/rent plausible", "ok": ok, "detail": f"deposit = {ratio:.1f} x rent"})

    elif doc_type == IDCARD:
        d = res["dob"]
        if d.best is not None:
            age = (date(2026, 12, 16) - _iso(d.best.value)).days / 365.25
            ok = 0 <= age <= 110
            xf["dob"] = int(ok)
            checks.append({"name": "dob plausible", "ok": ok, "detail": f"age {age:.0f}"})
        n = res["id_number"]
        if n.best is not None:
            xf["id_number"] = int(bool(n.best.checksum))
            checks.append({"name": "id checksum (Verhoeff)", "ok": bool(n.best.checksum),
                           "detail": "valid" if n.best.checksum else "checksum failed"})
    return checks, xf
