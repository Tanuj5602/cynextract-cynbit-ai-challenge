#!/usr/bin/env python3
"""Reproducible benchmark.  `python run_eval.py` rebuilds everything:

  1. synthetic corpora   dev (layouts A-C)   test (layouts A-C "seen" + D "unseen")
  2. OCR (cached)        digital PDFs use the text layer, scans go through Tesseract
  3. models              doc-type classifier + learned confidence model (dev only)
  4. evaluation          on the untouched test split, plus ablations
Results -> results/metrics.json, results/field_records.csv, models/*.joblib
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cynextract.calibrate import FEATURES, Calibrator, expected_calibration_error
from cynextract.classify import DocClassifier
from cynextract.compare import is_correct
from cynextract.ocr import RETRY_BELOW, Page, read_document
from cynextract.pipeline import AUTO, Pipeline
from cynextract.schemas import SCHEMAS, spec
from cynextract.synth import LEVELS, build_corpus, load_manifest

ROOT = Path(__file__).parent
DATA, RES, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
TARGET_PRECISION = 0.995


# ------------------------------------------------------------------ OCR cache
def _read(args):
    path, mode = args
    p = read_document(path, preprocessing=mode)
    p.image = None
    return p


def load_pages(rows: list[dict], mode: str = "adaptive", workers: int = 2) -> dict[str, Page]:
    if mode == "adaptive":                      # assemble from the "auto" and "full" caches (no duplicate OCR)
        first = load_pages(rows, "auto", workers)
        bad = [r for r in rows if first[r["id"]].source == "ocr" and first[r["id"]].mean_conf < RETRY_BELOW]
        second = load_pages(bad, "full", workers) if bad else {}
        out = {}
        for r in rows:
            p = first[r["id"]]
            if r["id"] in second:
                q = second[r["id"]]
                q.ocr_seconds += p.ocr_seconds
                q.retried = True
                p = q
            out[r["id"]] = p
        return out
    cache = DATA / "cache" / mode
    cache.mkdir(parents=True, exist_ok=True)
    pages, todo = {}, []
    for r in rows:
        f = cache / f"{r['id']}.pkl"
        if f.exists():
            pages[r["id"]] = pickle.load(open(f, "rb"))
        else:
            todo.append(r)
    if todo:
        print(f"  OCR [{mode}] {len(todo)} docs ...", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            for r, p in zip(todo, ex.map(_read, [(r["path"], mode) for r in todo], chunksize=2)):
                pickle.dump(p, open(cache / f"{r['id']}.pkl", "wb"))
                pages[r["id"]] = p
    return pages


# ------------------------------------------------------------------ records
def collect(rows, pages, pl: Pipeline, methods=None, constrain=True, keep_features=False):
    recs = []
    for r in rows:
        page = pages[r["id"]]
        t0 = time.time()
        res, checks, xf = pl.analyze(page, r["doc_type"], methods=methods, constrain=constrain)
        feats = pl.features(r["doc_type"], res, xf, page) if keep_features else {}
        dt = time.time() - t0
        for f, truth in r["truth"].items():
            b = res[f].best
            rec = dict(id=r["id"], doc_type=r["doc_type"], layout=r["layout"], level=r["level"],
                       seen=r["layout"] != "D", field=f, vtype=spec(r["doc_type"], f).vtype, truth=truth,
                       pred=None if b is None else b.value,
                       correct=bool(b is not None and is_correct(r["doc_type"], f, b.value, truth)),
                       found=b is not None, ocr_conf=None if b is None else b.ocr_conf,
                       n_methods=len(res[f].methods), via="|".join(sorted(res[f].methods)),
                       xf=xf[f], gated=bool(b is not None and (b.flags or xf[f] == 0 or b.checksum is False)),
                       extract_s=dt, ocr_s=page.ocr_seconds, source=page.source)
            if keep_features and f in feats:
                rec["x"] = feats[f]
            recs.append(rec)
    return recs


def error_kind(rec) -> str:
    if rec["correct"]:
        return "correct"
    if not rec["found"]:
        return "not_found"
    from rapidfuzz import fuzz
    p, t = str(rec["pred"]), str(rec["truth"])
    if rec["vtype"] in ("money",):
        a, b = f"{float(rec['pred']):.0f}", f"{float(rec['truth']):.0f}"
        near = len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 2 or fuzz.ratio(a, b) >= 80
    else:
        near = fuzz.ratio(p.lower(), t.lower()) >= 75
    return "ocr_misread" if near else "wrong_candidate"


def summarize(df: pd.DataFrame, conf_col: str, thr: float) -> dict:
    if df.empty:
        return {}
    auto = df[conf_col] >= thr
    wrong = ~df["correct"]
    n_auto = int(auto.sum())
    out = dict(n_fields=int(len(df)), accuracy=float(df["correct"].mean()),
               coverage=float(auto.mean()),
               auto_precision=float(df.loc[auto, "correct"].mean()) if n_auto else None,
               silent_error_rate=float((auto & wrong).mean()),
               error_catch_rate=float((wrong & ~auto).sum() / max(wrong.sum(), 1)) if wrong.any() else 1.0)
    return out


def doc_level(df: pd.DataFrame, conf_col: str, thr: float, check_ok: dict) -> dict:
    g = df.groupby("id")
    stp, stp_exact, exact, n = 0, 0, 0, 0
    review_fields = []
    for did, d in g:
        n += 1
        all_auto = bool((d[conf_col] >= thr).all()) and check_ok.get(did, True)
        all_ok = bool(d["correct"].all())
        exact += all_ok
        if all_auto:
            stp += 1
            stp_exact += all_ok
        review_fields.append(int((d[conf_col] < thr).sum()))
    return dict(n_docs=n, stp_rate=stp / n, stp_exact_rate=(stp_exact / stp) if stp else None,
                doc_exact_rate=exact / n, review_fields_per_doc=float(np.mean(review_fields)),
                fields_per_doc=float(len(df) / n))


def pr_curve(df: pd.DataFrame, conf_col: str, points: int = 40):
    out = []
    for t in np.linspace(0.0, 0.9999, points):
        m = df[conf_col] >= t
        if m.sum() == 0:
            continue
        out.append((float(m.mean()), float(df.loc[m, "correct"].mean()), float(t)))
    return out


# ------------------------------------------------------------------ main
def main(n_dev: int, n_test: int, force: bool):
    for d in (DATA, RES, MODELS):
        d.mkdir(exist_ok=True)
    dev_m, test_m = DATA / "dev" / "manifest.jsonl", DATA / "test" / "manifest.jsonl"
    if force or not dev_m.exists():
        print("building dev corpus", flush=True)
        build_corpus(DATA, "dev", seed=101, n_per_cell=n_dev, layouts=("A", "B", "C"))
    if force or not test_m.exists():
        print("building test corpus", flush=True)
        build_corpus(DATA, "test", seed=909, n_per_cell=n_test, layouts=("A", "B", "C", "D"))
    dev, test = load_manifest(dev_m), load_manifest(test_m)
    print(f"dev={len(dev)} docs  test={len(test)} docs", flush=True)

    dev_pages, test_pages = load_pages(dev), load_pages(test)

    # ---- classifier (dev only) ---------------------------------------------------------------
    clf = DocClassifier().fit([dev_pages[r["id"]].text for r in dev], [r["doc_type"] for r in dev])
    clf.save(MODELS / "classifier.joblib")
    pred = [clf.predict(test_pages[r["id"]].text)[0] for r in test]
    cls_acc = defaultdict(list)
    for r, p in zip(test, pred):
        cls_acc[("unseen_D" if r["layout"] == "D" else "seen_ABC")].append(p == r["doc_type"])
    classifier_metrics = {k: float(np.mean(v)) for k, v in cls_acc.items()}
    print("classifier", classifier_metrics, flush=True)

    # ---- confidence model: train on dev, out-of-fold for threshold / ECE -----------------------
    pl0 = Pipeline()
    dev_recs = [r for r in collect(dev, dev_pages, pl0, keep_features=True) if "x" in r]
    gated_dev = np.array([r["gated"] for r in dev_recs])
    X = np.stack([r["x"] for r in dev_recs])
    y = np.array([r["correct"] for r in dev_recs], dtype=int)
    groups = [r["id"] for r in dev_recs]
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        c = Calibrator().fit(X[tr], y[tr])
        oof[te] = c.predict_many(X[te])
    cal = Calibrator().fit(X, y)
    oof_eff = np.where(gated_dev, 0.0, oof)                 # hard gates are never auto-approved
    thr = cal.choose_threshold(oof_eff, y, TARGET_PRECISION)
    cal.save(MODELS / "calibrator.joblib")
    ece_oof = expected_calibration_error(oof, y)
    # OCR-confidence-only baseline threshold, chosen the same way
    ocr_dev = np.array([r["ocr_conf"] for r in dev_recs])
    base = Calibrator()
    base_thr = base.choose_threshold(ocr_dev, y, TARGET_PRECISION)
    coef = dict(zip(FEATURES, cal.model[-1].coef_[0].round(3).tolist()))
    print(f"dev fields={len(y)}  tier1 acc={y.mean():.3f}  threshold={thr:.3f}  ECE(oof)={ece_oof:.4f}", flush=True)

    # ---- test ---------------------------------------------------------------------------------
    pl = Pipeline(calibrator=cal, classifier=clf, threshold=thr)
    recs = collect(test, test_pages, pl, keep_features=True)
    for r in recs:
        r["p"] = cal.predict(r.pop("x")) if "x" in r else 0.0
        r["ocr_conf_f"] = r["ocr_conf"] if r["ocr_conf"] is not None else 0.0
        r["kind"] = error_kind(r)
    df = pd.DataFrame(recs)
    df["p_raw"] = df["p"]
    df["p"] = np.where(df["gated"], np.minimum(df["p_raw"], thr - 1e-3), df["p_raw"])   # hard rules override the score
    df["status"] = np.where(~df["found"], "missing", np.where(df["p"] >= thr, "auto", "review"))
    df.drop(columns=[]).to_csv(RES / "field_records.csv", index=False)

    # doc-level checks (constraint failures block straight-through)
    check_ok = {}
    for r in test:
        res, checks, xf = pl.analyze(test_pages[r["id"]], r["doc_type"])
        check_ok[r["id"]] = all(c["ok"] for c in checks)

    df["check_ok"] = df["id"].map(check_ok)
    df.to_csv(RES / "field_records.csv", index=False)
    seen, unseen = df[df.seen], df[~df.seen]
    M = {"config": dict(target_precision=TARGET_PRECISION, threshold=thr, n_dev_docs=len(dev), n_test_docs=len(test),
                        n_dev_fields=len(y), n_test_fields=len(df)),
         "classifier": classifier_metrics,
         "calibration": dict(ece_oof=ece_oof, dev_accuracy=float(y.mean()), coefficients=coef)}
    for name, d in (("seen", seen), ("unseen", unseen), ("all", df)):
        M[name] = {**summarize(d, "p", thr), **doc_level(d, "p", thr, check_ok)}
    M["baseline_ocr_conf"] = {n: summarize(d, "ocr_conf_f", base_thr) | {"threshold": base_thr}
                              for n, d in (("seen", seen), ("unseen", unseen))}

    # by slices
    def sl(d, col):
        return {str(k): summarize(g, "p", thr) for k, g in d.groupby(col)}
    M["by_level_seen"], M["by_level_unseen"] = sl(seen, "level"), sl(unseen, "level")
    M["by_doc_type_seen"], M["by_doc_type_unseen"] = sl(seen, "doc_type"), sl(unseen, "doc_type")
    M["by_field_seen"] = {f"{k[0]}.{k[1]}": summarize(g, "p", thr) for k, g in seen.groupby(["doc_type", "field"])}
    M["by_field_unseen"] = {f"{k[0]}.{k[1]}": summarize(g, "p", thr) for k, g in unseen.groupby(["doc_type", "field"])}
    M["by_layout"] = sl(df, "layout")
    M["error_kinds_seen"] = seen[~seen.correct]["kind"].value_counts().to_dict()
    M["error_kinds_unseen"] = unseen[~unseen.correct]["kind"].value_counts().to_dict()
    M["silent_errors_seen"] = seen[(seen.p >= thr) & (~seen.correct)][
        ["id", "field", "truth", "pred", "p", "kind"]].astype(str).to_dict("records")
    M["silent_errors_unseen"] = unseen[(unseen.p >= thr) & (~unseen.correct)][
        ["id", "field", "truth", "pred", "p", "kind"]].astype(str).to_dict("records")

    # confidence curves
    M["pr_curve_calibrated_seen"] = pr_curve(seen[seen.found], "p")
    M["pr_curve_ocr_seen"] = pr_curve(seen[seen.found], "ocr_conf_f")
    M["pr_curve_calibrated_unseen"] = pr_curve(unseen[unseen.found], "p")
    M["pr_curve_ocr_unseen"] = pr_curve(unseen[unseen.found], "ocr_conf_f")
    found = seen[seen.found]
    M["reliability_seen"] = [
        dict(lo=float(lo), n=int(m.sum()), mean_p=float(found.loc[m, "p"].mean()),
             acc=float(found.loc[m, "correct"].mean()))
        for lo in np.linspace(0, 0.9, 10)
        for m in [(found.p >= lo) & (found.p < lo + 0.1 + (1e-9 if lo > 0.89 else 0))] if m.sum() > 0]
    M["ece_test_seen"] = expected_calibration_error(found.p.to_numpy(), found.correct.to_numpy().astype(int))

    # ablation: candidate methods (tier-1 argmax accuracy, seen layouts)
    abl = {}
    seen_rows = [r for r in test if r["layout"] != "D"]
    for label, methods, constrain in [("kv only", {"kv"}, False), ("+ prose patterns", {"kv", "prose"}, False),
                                      ("+ context mining", {"kv", "prose", "context"}, False),
                                      ("+ checksummed patterns", {"kv", "prose", "context", "pattern"}, False),
                                      ("+ cross-field constraints (full)", None, True)]:
        rr = pd.DataFrame(collect(seen_rows, test_pages, pl0, methods=methods, constrain=constrain))
        abl[label] = float(rr.correct.mean())
    M["ablation_methods_seen"] = abl

    # ablation: OCR preprocessing on scanned docs of seen layouts
    scans = [r for r in test if r["layout"] != "D" and r["level"] != "digital"]
    ocr_abl = {}
    for mode in ("none", "auto", "full", "adaptive"):
        pg = load_pages(scans, mode)
        rr = pd.DataFrame(collect(scans, pg, pl0))
        ocr_abl[mode] = {lvl: float(g.correct.mean()) for lvl, g in rr.groupby("level")} | {"all": float(rr.correct.mean())}
        ocr_abl[mode]["mean_ocr_seconds"] = float(np.mean([pg[r["id"]].ocr_seconds for r in scans]))
    M["ablation_ocr_preprocessing"] = ocr_abl

    # latency
    docs = df.groupby("id").agg(extract_s=("extract_s", "first"), ocr_s=("ocr_s", "first"), source=("source", "first"))
    M["retry_rate_scans"] = float(np.mean([test_pages[r["id"]].retried for r in test if r["level"] != "digital"]))
    M["latency"] = {"median_s": float((docs.extract_s + docs.ocr_s).median()),
                    "p95_s": float((docs.extract_s + docs.ocr_s).quantile(.95)),
                    "scan_median_s": float((docs[docs.source == "ocr"].extract_s + docs[docs.source == "ocr"].ocr_s).median()),
                    "digital_median_s": float((docs[docs.source != "ocr"].extract_s + docs[docs.source != "ocr"].ocr_s).median())}

    json.dump(M, open(RES / "metrics.json", "w"), indent=1, default=float)
    print(json.dumps({k: M[k] for k in ("config", "classifier", "seen", "unseen", "baseline_ocr_conf",
                                        "ablation_methods_seen", "ablation_ocr_preprocessing", "latency")},
                     indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.n_dev, a.n_test, a.force)
