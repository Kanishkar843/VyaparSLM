"""Fit and measure a small character n-gram intent classifier."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .data import read_split, sha
from .evaluation import intent_scores, sliced, timings


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    train = read_split(data, "train")
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True),
        LinearSVC(class_weight="balanced", random_state=843),
    )
    start = perf_counter()
    model.fit([row["text"] for row in train], [row["target"]["intent"] for row in train])
    fit_seconds = perf_counter() - start
    model_path = output / "intent.joblib"
    joblib.dump(model, model_path, compress=3)
    summary = {
        "classifier": "character TF-IDF (2-5) with class-weighted LinearSVC",
        "fit_seconds": fit_seconds, "model_bytes": model_path.stat().st_size,
        "training_rows": len(train), "data_manifest_sha256": sha(data / "manifest.json"),
        "splits": {},
    }
    start = perf_counter()
    model = joblib.load(model_path)
    summary["model_load_seconds"] = perf_counter() - start
    for split in ("validation", "test"):
        rows = read_split(data, split)
        predictions, durations = [], []
        for row in rows:
            start = perf_counter()
            predictions.append(str(model.predict([row["text"]])[0]))
            durations.append((perf_counter() - start) * 1000)
        summary["splits"][split] = {
            "latency_ms": timings(durations),
            "slices": sliced(rows, predictions, intent_scores),
        }
    (output / "classical.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.data, args.output)
    print("Classical test intent accuracy", report["splits"]["test"]["slices"]["all"]["intent_accuracy"])


if __name__ == "__main__":
    main()
