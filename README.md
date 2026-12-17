# CynExtract - confidence-aware document extraction

Proof of concept for **Opportunity 1** in the Cynbit AI/ML challenge: one reusable engine that turns
rental agreements, ID cards and GST invoices (digital PDFs *and* phone-camera scans) into structured
JSON, and - crucially - **knows when it is unsure**. Every field is either auto-approved or routed to a
human. Nothing is silently guessed.

```
read  ->  classify  ->  extract (4 evidence sources)  ->  business rules  ->  calibrated confidence  ->  route
text layer / OCR      char-ngram     kv | prose |           subtotal+tax=total     logistic regression     auto-approve
adaptive preproc      TF-IDF + LR    context | checksum     date order, Verhoeff    + hard gates            or review queue
```

## Quick start

```bash
# system deps (Debian/Ubuntu):  sudo apt-get install tesseract-ocr poppler-utils
pip install -r requirements.txt

streamlit run app.py          # interactive demo (14 bundled sample documents)
python -m pytest tests -q     # 32 tests
python run_eval.py            # rebuild corpora, train models, benchmark (~12 min on 2 CPU cores, OCR is cached)
python analyze_results.py     # bootstrap CIs + figures
```

Google Colab: open `CynExtract_Colab.ipynb`, upload this folder as a zip, run all cells.

## What is in the box

| Path | Purpose |
|---|---|
| `cynextract/ocr.py` | PDF text layer or Tesseract; geometry-aware lines/cells; **adaptive** preprocessing |
| `cynextract/extract.py` | candidate generation: key-value, prose, context mining, checksummed patterns |
| `cynextract/constraints.py` | cross-field rules; disambiguation + single-fault arithmetic repair |
| `cynextract/validators.py` | Verhoeff, GSTIN checksum, checksum-guided OCR repair, OCR-tolerant money/date parsing |
| `cynextract/calibrate.py` | learned P(correct), threshold selection for a target precision, ECE |
| `cynextract/pipeline.py` | orchestration, hard gates, Tier-2 escalation |
| `cynextract/llm.py` | Tier-2 LLM extraction (tool-use JSON schema, grounding check, agreement rule) |
| `cynextract/synth.py` | synthetic document factory with exact labels + scan degradation |
| `cynextract/pii.py` | masking / redaction |
| `run_eval.py`, `analyze_results.py` | reproducible benchmark, ablations, bootstrap CIs, figures |
| `results/` | `metrics.json`, `confidence_intervals.json`, `field_records.csv`, `figures/` |

## Headline results (held-out test split, synthetic data - see limitations)

| | Seen layouts A-C (1,008 fields, 144 docs) | **Unseen** layout D (336 fields, 48 docs) |
|---|---|---|
| Best-guess field accuracy | 94.2 % [91.5, 96.6] | 46.4 % |
| Fields auto-approved | 77.3 % | 38.7 % |
| Precision of auto-approved fields | **99.87 %** | 100 % |
| Wrong *and* auto-approved ("silent errors") | **0.10 %** (1 field) | 0 fields |
| Wrong fields that were caught for review | 98.3 % | 100 % |
| Straight-through documents (all fields auto) | 54.9 % - **100 % fully correct** | 0 % (by design) |
| Human-touched fields per document | 1.6 of 7 | 4.3 of 7 |

95 % intervals are bootstrap over documents. Digital PDFs: 100 % accuracy, 3 ms. Scans: median 0.6 s on CPU.

## Limitations (read these)

* **All documents are synthetic.** They reproduce layout variety and scan damage realistically but not
  the full messiness of real documents (stamps, handwriting, folded pages, Devanagari text). Treat the
  numbers as a measurement of the *method*, not a forecast of production accuracy.
* The unseen layout shows the rule engine does **not** generalise to new wordings - it fails safe
  (routes to review) rather than wrong. The Tier-2 LLM path is the designed remedy.
* **The Tier-2 LLM path is implemented and unit-tested with a stub client but was not run against a live
  model** (no API key in the build environment). Its accuracy is therefore not reported.
* Learned confidence ranks fields about as well as raw OCR confidence on this data; the safety gain comes
  from the hard gates and constraints. The learned model's job is calibration (ECE ~ 0.01).

## Privacy

Synthetic data only. ID numbers are masked in all default outputs and blacked out on displayed images.
Tier-1 runs fully offline. If the optional LLM tier is enabled, only OCR text of *uncertain fields' documents*
leaves the machine - see the Technical Approach Report for the compliance discussion (DPDP Rules 2025, UIDAI masking).
