"""CynExtract demo - confidence-aware document extraction.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from cynextract.calibrate import Calibrator
from cynextract.classify import DocClassifier
from cynextract.pii import mask_value, redact_region
from cynextract.pipeline import AUTO, MISSING, REVIEW, Pipeline

ROOT = Path(__file__).parent
SAMPLES = ROOT / "demo_samples"
GREEN, AMBER, GREY = (23, 160, 60), (0, 150, 255), (150, 150, 150)       # BGR for OpenCV

st.set_page_config(page_title="CynExtract", page_icon="📄", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1400px}
.chip{display:inline-block;padding:2px 9px;border-radius:10px;font-size:.78rem;font-weight:600}
.auto{background:#e3f6e8;color:#0a6b1f}.review{background:#fff0d9;color:#8a5200}.missing{background:#fde6e6;color:#a11}
.kpi{border:1px solid #e6e6e6;border-radius:10px;padding:10px 14px}.kpi b{font-size:1.5rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline(use_llm: bool) -> Pipeline:
    cal = Calibrator.load(ROOT / "models" / "calibrator.joblib")
    clf = DocClassifier.load(ROOT / "models" / "classifier.joblib")
    llm_fn = None
    if use_llm:
        from cynextract.llm import make_anthropic_fn
        llm_fn = make_anthropic_fn()
    return Pipeline(cal, clf, llm_fn)


def page_image(path: str, page) -> np.ndarray:
    if page.image is not None:
        img = page.image
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    with tempfile.TemporaryDirectory() as td:                 # digital PDF -> raster at the same 200 dpi
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", path, f"{td}/p"], check=True)
        return cv2.imread(f"{td}/p.png")


def annotate(img: np.ndarray, result, mask_pii: bool) -> np.ndarray:
    out = img.copy()
    for f in result.fields.values():
        if f.bbox is None:
            continue
        if mask_pii and f.name == "id_number":
            out = redact_region(out, f.bbox)
        col = GREEN if f.status == AUTO else AMBER
        x0, y0, x1, y1 = f.bbox
        cv2.rectangle(out, (x0 - 4, y0 - 3), (x1 + 4, y1 + 3), col, 3)
    return out


st.title("📄 CynExtract")
st.caption("Confidence-aware document extraction for rental agreements, ID cards and GST invoices. "
           "Every field is either auto-approved or routed to a human - never silently guessed.")

with st.sidebar:
    st.header("Document")
    names = sorted(p.name for p in SAMPLES.glob("*") if p.suffix in (".pdf", ".png"))
    src = st.radio("Source", ["Sample", "Upload"], horizontal=True)
    path = None
    if src == "Sample":
        pick = st.selectbox("Sample document", names, index=names.index("rental_B_noisy_scan.png") if "rental_B_noisy_scan.png" in names else 0)
        path = str(SAMPLES / pick)
    else:
        up = st.file_uploader("PDF / PNG / JPG", type=["pdf", "png", "jpg", "jpeg"])
        if up:
            tmp = Path(tempfile.gettempdir()) / f"cx_{up.name}"
            tmp.write_bytes(up.getbuffer())
            path = str(tmp)
    st.header("Settings")
    mask_pii = st.toggle("Mask personal identifiers", value=True,
                         help="ID numbers show only the last 4 digits; the image region is blacked out.")
    use_llm = st.toggle("Tier-2 LLM for uncertain fields", value=False, disabled="ANTHROPIC_API_KEY" not in os.environ,
                        help="Needs ANTHROPIC_API_KEY. Off by default; Tier-1 runs fully offline on CPU.")
    pl = load_pipeline(use_llm)
    thr = st.slider("Auto-approve threshold", 0.50, 0.999, float(pl.threshold), 0.005,
                    help="Higher = safer, more human review. Default was chosen on the dev split for ~99.5% precision.")
    pl.threshold = thr
    st.caption("Everything here uses synthetic documents; no real personal data.")

tab1, tab2, tab3 = st.tabs(["Extract & review", "Benchmark", "How it works"])

with tab1:
    if not path:
        st.info("Pick a sample or upload a document in the sidebar.")
    else:
        result = pl.process(path)
        page = result.page
        img = page_image(path, page)
        sh = result.to_dict(mask_pii=mask_pii)
        n_auto = sum(f.status == AUTO for f in result.fields.values())
        n = len(result.fields)
        c = st.columns(5)
        kp = [("Document type", result.doc_type.replace("_", " ")), ("Read via", result.source + (" (retry)" if getattr(page, "retried", False) else "")),
              ("Mean OCR confidence", f"{result.ocr_conf:.0f}"), ("Auto-approved", f"{n_auto}/{n} fields"),
              ("Straight-through", "✅ yes" if result.straight_through else "👀 needs review")]
        for col, (k, v) in zip(c, kp):
            col.markdown(f"<div class='kpi'>{k}<br><b>{v}</b></div>", unsafe_allow_html=True)
        st.write("")
        L, R = st.columns([1, 1.15], gap="large")
        with L:
            st.image(cv2.cvtColor(annotate(img, result, mask_pii), cv2.COLOR_BGR2RGB), width="stretch",
                     caption="Green box = auto-approved, orange = needs review")
        with R:
            rows = []
            for k, f in result.fields.items():
                val = mask_value(k, f.value) if mask_pii else f.value
                rows.append({"Field": k, "Value": "" if val is None else str(val),
                             "Confidence": f.confidence, "Status": f.status,
                             "Evidence": ", ".join(f.sources), "Notes": "; ".join(f.issues)})
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch", height=330, column_config={
                "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Status": st.column_config.TextColumn(width="small")})
            if result.checks:
                st.markdown("**Business-rule checks**")
                for ch in result.checks:
                    st.markdown(f"{'✅' if ch['ok'] else '❌'} `{ch['name']}` - {ch['detail']}")

            todo = [f for f in result.fields.values() if f.status != AUTO]
            st.markdown(f"### Review queue ({len(todo)})")
            if not todo:
                st.success("Nothing to review - all fields were auto-approved.")
            with st.form("review"):
                edits = {}
                for f in todo:
                    default = f.value if f.value is not None else (f.suggestion if f.suggestion is not None else "")
                    hint = f"suggestion: {f.suggestion}" if f.suggestion is not None else ("; ".join(f.issues) or "not found")
                    edits[f.name] = st.text_input(f"{f.name}", value="" if default is None else str(default), help=hint)
                ok = st.form_submit_button("Confirm & export", type="primary")
            if ok:
                final = {k: (v.value if v.status == AUTO else edits.get(k)) for k, v in result.fields.items()}
                final = {k: mask_value(k, v) if mask_pii else v for k, v in final.items()}
                payload = {"doc_type": result.doc_type, "fields": final,
                           "human_reviewed_fields": [f.name for f in todo]}
                st.json(payload)
                st.download_button("Download JSON", json.dumps(payload, indent=2), "extraction.json", "application/json")

        gt = json.loads((SAMPLES / "ground_truth.json").read_text()).get(Path(path).name) if path.startswith(str(SAMPLES)) else None
        if gt:
            with st.expander("Compare with ground truth (synthetic sample)"):
                from cynextract.compare import is_correct
                comp = [{"Field": k, "Truth": str(mask_value(k, v) if mask_pii else v),
                         "Extracted": str(mask_value(k, result.fields[k].value) if mask_pii else result.fields[k].value),
                         "Correct": is_correct(result.doc_type, k, result.fields[k].value, v),
                         "Auto-approved": result.fields[k].status == AUTO} for k, v in gt["truth"].items()]
                st.dataframe(pd.DataFrame(comp), hide_index=True, width="stretch")
                st.caption("A wrong value is acceptable only when it is *not* auto-approved - that is the safety property.")
        with st.expander("Raw JSON"):
            st.json(sh)

with tab2:
    mp = ROOT / "results" / "metrics.json"
    if not mp.exists():
        st.warning("Run `python run_eval.py` first.")
    else:
        M = json.loads(mp.read_text())
        ci = json.loads((ROOT / "results" / "confidence_intervals.json").read_text()) if (ROOT / "results" / "confidence_intervals.json").exists() else {}
        st.subheader(f"Held-out test set: {M['config']['n_test_docs']} documents, {M['config']['n_test_fields']:,} fields")
        s, u = M["seen"], M["unseen"]
        cols = st.columns(5)
        def kpi(col, label, val, sub=""):
            col.markdown(f"<div class='kpi'>{label}<br><b>{val}</b><br><span style='color:#666;font-size:.8rem'>{sub}</span></div>", unsafe_allow_html=True)
        kpi(cols[0], "Field accuracy (best guess)", f"{s['accuracy']:.1%}", "seen layouts")
        kpi(cols[1], "Auto-approved", f"{s['coverage']:.1%}", f"precision {s['auto_precision']:.1%}")
        kpi(cols[2], "Silent errors", f"{s['silent_error_rate']:.2%}", "wrong AND auto-approved")
        kpi(cols[3], "Straight-through docs", f"{s['stp_rate']:.0%}", f"{s['stp_exact_rate']:.1%} fully correct")
        kpi(cols[4], "Unseen layout: silent errors", f"{u['silent_error_rate']:.2%}", f"{1-u['coverage']:.0%} routed to review")
        st.write("")
        figs = ROOT / "results" / "figures"
        g1, g2 = st.columns(2)
        g1.image(str(figs / "fig2_by_quality.png"))
        g2.image(str(figs / "fig5_routing.png"))
        g3, g4 = st.columns(2)
        g3.image(str(figs / "fig4_ocr_preprocessing.png"))
        g4.image(str(figs / "fig3_ablation_methods.png"))
        g5, g6 = st.columns(2)
        g5.image(str(figs / "fig1_precision_coverage.png"))
        g6.image(str(figs / "fig6_reliability.png"))
        with st.expander("Confidence intervals (bootstrap over documents, 95%)"):
            if ci:
                st.dataframe(pd.DataFrame({k: {m: f"{v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for m, v in d.items()}
                                           for k, d in ci.items()}).T)

with tab3:
    st.markdown("""
**Pipeline** &nbsp; read → classify → extract (4 independent evidence sources) → business-rule constraints → learned confidence → route

1. **Read.** Digital PDFs use the text layer (exact, ~2 ms). Scans go through Tesseract with *adaptive* preprocessing: light first, heavy retry only if the page reads badly.
2. **Classify.** Character n-gram TF-IDF + logistic regression (robust to OCR typos).
3. **Extract.** Label-anchored key-value, prose clause patterns, keyword-scored value mining, checksummed IDs (Verhoeff, GSTIN).
4. **Constrain.** `subtotal + tax = total`, date order, plausible deposit/rent. Constraints both *disambiguate* and *repair* single-digit OCR errors.
5. **Calibrate.** A small logistic regression turns the evidence into P(correct). Hard gates (failed rule, failed checksum, misread-looking token) always force review.
6. **Route.** Auto-approve above the threshold, otherwise queue for a human (optionally pre-filled by an LLM that must quote the document verbatim).

Privacy: identifiers are masked by default, images are redacted, nothing leaves the machine unless the optional LLM tier is enabled.
""")
