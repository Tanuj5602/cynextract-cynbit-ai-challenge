import random
from datetime import date

import numpy as np
import pytest

from cynextract import constraints
from cynextract.calibrate import Calibrator
from cynextract.extract import Candidate, Resolved, generate_candidates, resolve
from cynextract.llm import build_tool, is_grounded
from cynextract.ocr import read_document
from cynextract.pii import mask_value
from cynextract.pipeline import AUTO, REVIEW, Pipeline
from cynextract.synth import (gen_id, gen_invoice, gen_rental, indian_group, make_gstin, make_id_number)
from cynextract.validators import (add_months, clean_name, gstin_valid, parse_date, parse_money,
                                   repair_with_checksum, verhoeff_check_digit, verhoeff_valid)


# ---------------------------------------------------------------- validators
def test_verhoeff_roundtrip_and_detects_single_digit_errors():
    rng = random.Random(1)
    for _ in range(200):
        n = make_id_number(rng)
        assert verhoeff_valid(n)
        i = rng.randrange(12)
        bad = n[:i] + str((int(n[i]) + rng.randint(1, 9)) % 10) + n[i + 1:]
        assert not verhoeff_valid(bad)             # Verhoeff catches every single-digit substitution


def test_gstin_checksum():
    rng = random.Random(2)
    g = make_gstin(rng)
    assert gstin_valid(g)
    assert not gstin_valid(g[:-1] + ("A" if g[-1] != "A" else "B"))


def test_checksum_guided_repair_fixes_ocr_confusion_and_refuses_ambiguity():
    rng = random.Random(3)
    g = make_gstin(rng)
    corrupted = g.replace(g[5], "O") if g[5] == "0" else g[:5] + {"5": "S", "8": "B", "1": "I", "0": "O"}.get(g[5], g[5]) + g[6:]
    fixed = repair_with_checksum(corrupted, gstin_valid)
    assert fixed in (g, None)                       # either the original or a refusal - never a different guess
    assert repair_with_checksum(g, gstin_valid) == g


@pytest.mark.parametrize("txt,val", [("Rs. 32.500", 32500), ("Rs.1,1 3,000", 113000), ("INR 1,18,000.50", 118000.5),
                                     ("Rs. 51,000/-, payable", 51000), ("93,330.00", 93330)])
def test_money_is_ocr_tolerant(txt, val):
    assert parse_money(txt) == val


def test_money_rejects_garbage_and_percentages():
    assert parse_money("(if6174tA8g).00") is None
    assert parse_money("GST @ 18%") is None


def test_dates():
    assert parse_date("12 March 2025") == "2025-03-12"
    assert parse_date("03-08-2024") == "2024-08-03"        # day-first (Indian convention)
    assert parse_date("O1/O7/2O23") == "2023-07-01"        # letter O instead of zero
    assert parse_date("32/13/2025") is None


def test_names_and_helpers():
    assert clean_name("” Shri Harish Joshi") == "Harish Joshi"
    assert clean_name("Mrs. Sunita Sharma, residing at Flat 3") == "Sunita Sharma"
    assert indian_group(1234567.5, 2) == "12,34,567.50"
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)


# ---------------------------------------------------------------- extraction on digital PDFs
def _digital(tmp_path, gen, layout, seed):
    rng = random.Random(seed)
    doc = gen(rng, layout, str(tmp_path / f"d_{layout}.pdf"))
    return doc, read_document(doc.pdf_path)


@pytest.mark.parametrize("gen,dt", [(gen_rental, "rental_agreement"), (gen_id, "id_card"), (gen_invoice, "invoice")])
@pytest.mark.parametrize("layout", ["A", "B", "C"])
def test_seen_layouts_extract_perfectly_from_digital_pdf(tmp_path, gen, dt, layout):
    from cynextract.compare import is_correct
    doc, page = _digital(tmp_path, gen, layout, seed=hash((dt, layout)) % 1000)
    assert page.source == "text-layer"
    res, checks, xf = Pipeline().analyze(page, dt)
    wrong = [f for f, t in doc.truth.items() if not (res[f].best and is_correct(dt, f, res[f].best.value, t))]
    assert wrong == []
    assert all(c["ok"] for c in checks)


def test_unseen_layout_fails_safe_not_wrong(tmp_path):
    from cynextract.compare import is_correct
    doc, page = _digital(tmp_path, gen_rental, "D", seed=5)
    res, _, _ = Pipeline().analyze(page, "rental_agreement")
    for f in ("landlord_name", "tenant_name", "property_address"):
        assert res[f].best is None or is_correct("rental_agreement", f, res[f].best.value, doc.truth[f])


# ---------------------------------------------------------------- constraints
def _resolved(field, values, via="kv"):
    cands = [Candidate(field, v, str(v), via, label_score=1.0) for v in values]
    return resolve(cands, field)


def test_arithmetic_repair_fixes_dropped_leading_digit_when_gst_slab_agrees():
    res = {"subtotal": _resolved("subtotal", [36000.0]), "gst_amount": _resolved("gst_amount", [150480.0]),
           "total": _resolved("total", [986480.0])}
    checks, xf = constraints.apply("invoice", res)
    assert res["subtotal"].best.value == 836000.0
    assert xf["subtotal"] == 1 and any(c["name"] == "arithmetic_repair" for c in checks)


def test_arithmetic_repair_refuses_when_ambiguous():
    res = {"subtotal": _resolved("subtotal", [100000.0]), "gst_amount": _resolved("gst_amount", [7000.0]),
           "total": _resolved("total", [140000.0])}
    checks, xf = constraints.apply("invoice", res)
    assert xf["total"] == 0 and res["total"].best.value == 140000.0     # left alone, flagged


def test_constraint_solver_picks_consistent_combination():
    res = {"subtotal": _resolved("subtotal", [1000.0, 5000.0]), "gst_amount": _resolved("gst_amount", [180.0]),
           "total": _resolved("total", [1180.0])}
    constraints.apply("invoice", res)
    assert res["subtotal"].best.value == 1000.0


def test_missing_amount_is_derived_and_flagged():
    res = {"subtotal": _resolved("subtotal", []), "gst_amount": _resolved("gst_amount", [180.0]),
           "total": _resolved("total", [1180.0])}
    checks, _ = constraints.apply("invoice", res)
    assert res["subtotal"].best.value == 1000.0 and res["subtotal"].best.via == "derived"


# ---------------------------------------------------------------- pipeline policy
def test_hard_gate_overrides_learned_confidence(tmp_path):
    class AlwaysSure(Calibrator):
        def __init__(self):
            super().__init__(); self.fitted = True
        def predict(self, x): return 0.9999
    doc, page = _digital(tmp_path, gen_invoice, "A", seed=11)
    # corrupt the total so subtotal + tax != total
    pl = Pipeline(calibrator=AlwaysSure(), threshold=0.5)
    for l in page.lines:
        if l.text.startswith("Grand Total"):
            l.words[-1].text = "9,99,999.00"
    out = pl.process_page(page, "invoice")
    assert not out.straight_through
    assert out.fields["total"].status == REVIEW
    assert any("gate" in i for i in out.fields["total"].issues + out.fields["subtotal"].issues + out.fields["gst_amount"].issues)


def test_pii_masking():
    assert mask_value("id_number", "123456789012") == "XXXX XXXX 9012"
    assert mask_value("name", "Asha") == "Asha"


def test_threshold_selection_meets_precision_target():
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < p).astype(int)
    c = Calibrator()
    thr = c.choose_threshold(p, y, 0.95)
    assert y[p >= thr].mean() >= 0.94


# ---------------------------------------------------------------- LLM tier (stub client)
def test_grounding_rejects_hallucinated_values():
    text = "Landlord: Rajesh Kumar\nTenant: Anita Verma\nRent Rs. 15,000"
    assert is_grounded("Rajesh Kumar", text)
    assert not is_grounded("Suresh Patel", text)
    assert not is_grounded("", text)


def test_tool_schema_lists_only_requested_fields():
    t = build_tool("rental_agreement", ["tenant_name", "monthly_rent"])
    assert set(t["input_schema"]["properties"]) == {"tenant_name", "monthly_rent"}


def test_llm_agreement_auto_approves_but_lone_suggestion_does_not(tmp_path):
    class Low(Calibrator):
        def __init__(self):
            super().__init__(); self.fitted = True
        def predict(self, x): return 0.1                 # force everything into the uncertain bucket
    doc, page = _digital(tmp_path, gen_rental, "B", seed=21)
    t = doc.truth
    stub = lambda dt, text, fields: {"tenant_name": t["tenant_name"], "landlord_name": "Totally Made Up Person",
                                      "monthly_rent": str(t["monthly_rent"])}
    pl = Pipeline(calibrator=Low(), llm_fn=stub, threshold=0.5)
    out = pl.process_page(page, "rental_agreement")
    assert out.fields["tenant_name"].status == AUTO                     # agrees with an independent tier-1 candidate
    assert out.fields["landlord_name"].status == REVIEW                 # ungrounded -> discarded


def test_llm_failure_never_breaks_pipeline(tmp_path):
    def boom(*a, **k): raise TimeoutError("api down")
    class Low(Calibrator):
        def __init__(self):
            super().__init__(); self.fitted = True
        def predict(self, x): return 0.1
    doc, page = _digital(tmp_path, gen_id, "A", seed=4)
    out = Pipeline(calibrator=Low(), llm_fn=boom, threshold=0.5).process_page(page, "id_card")
    assert out.fields["name"].status == REVIEW and any(c["name"] == "llm_tier" for c in out.checks)
