"""Group-aware out-of-fold calibration metrics for invoice-field confidence."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "invoice_rag_eval"
FEATURES = ["ocr_confidence", "fuzzy_match_score", "regex_format_valid"]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    score = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & (p < high if high < 1 else p <= high)
        if mask.any():
            score += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(score)


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"ece": ece(y, p), "brier_score": float(np.mean((p - y) ** 2))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DATA / "ocr_ground_truth.json")
    args = parser.parse_args()
    source = args.input if args.input.exists() else DATA / "ground_truth.json"
    records = json.loads(source.read_text(encoding="utf-8"))
    rows = [row for invoice in records for row in invoice["fields"]]
    if len(rows) < 30 or len({row["is_correct"] for row in rows}) < 2:
        raise SystemExit("Need at least 30 labeled fields and both correct/incorrect outcomes; run build_invoice_calibration_data.py first.")
    x = np.asarray([[float(row.get(name, 0.0)) for name in FEATURES] for row in rows])
    y = np.asarray([int(row["is_correct"]) for row in rows])
    groups = np.asarray([row["document_id"] for row in rows])
    splits = min(5, len(set(groups)))
    cv = GroupKFold(n_splits=splits)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    oof = cross_val_predict(model, x, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    baseline = np.mean(x, axis=1)
    baseline_metrics = calibration_metrics(y, baseline)
    calibrated_metrics = calibration_metrics(y, oof)
    accept = oof >= 0.85
    coverage = float(accept.mean())
    precision = float(y[accept].mean()) if accept.any() else None
    for invoice in records:
        invoice["fields"] = [r for r in rows if r["document_id"] == invoice["document_id"]]
    model.fit(x, y)
    joblib.dump({"model": model, "features": FEATURES, "threshold": 0.85}, DATA / "field_confidence_calibrator.joblib")
    for row, probability in zip(rows, oof):
        row["calibrated_probability_oof"] = float(probability)
        row["needs_review"] = bool(probability < 0.85)
    (DATA / "calibration_predictions.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    result = {
        "source": str(source.name), "n_invoices": len(set(groups)), "n_labeled_fields": len(y), "class_counts": {"incorrect": int((y == 0).sum()), "correct": int((y == 1).sum())},
        "cv": f"{splits}-fold GroupKFold by invoice; out-of-fold probabilities", "baseline_raw_feature_mean": baseline_metrics,
        "calibrated_oof": calibrated_metrics, "auto_accept_threshold": 0.85, "auto_accept_precision": precision,
        "coverage": coverage, "review_count": int((~accept).sum()), "caveat": "Small 15-invoice development sample with highly imbalanced field correctness; use only as a calibration pilot, not a production probability claim.",
    }
    (DATA / "calibration_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
