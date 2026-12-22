#!/usr/bin/env python3
"""
Check that features.py reproduces the Week 4 feature files the notebook produced.

Compared (only for files that exist in BOTH folders):
    label encoder, {split}_metadata.csv      -> identical
    BoW / TF-IDF matrices + vocabularies     -> identical (deterministic)
    GloVe vectors                            -> identical (deterministic)
    MiniLM (bert_*.npy)                      -> equal within 1e-4 (CPU/GPU float differences)
    Word2Vec                                 -> shapes only: the notebook trained it with 4 worker
                                                threads, which is not repeatable, so its vectors
                                                can differ from run to run

Usage
    python src/verify_features_against_legacy.py \
        --new data/features  --legacy <.../week4_features>
Exit code 0 = no difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

SPLITS = ("train", "validation", "test")
VERSIONS = ("raw", "lemmatized")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True)
    ap.add_argument("--legacy", required=True)
    args = ap.parse_args(argv)
    new, old = Path(args.new), Path(args.legacy)
    results, skipped = [], []

    def check(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
        results.append(ok)

    def both(name, old_name=None):
        if (new / name).exists() and (old / (old_name or name)).exists():
            return True
        skipped.append(name)
        return False

    # The notebook's 4-class folder (week5_four_class) names two things differently
    old_encoder = "label_encoder_4class.joblib" if (old / "label_encoder_4class.joblib").exists() else "label_encoder.joblib"
    if both("label_encoder.joblib", old_encoder):
        a, b = joblib.load(new / "label_encoder.joblib"), joblib.load(old / old_encoder)
        check("label_encoder classes", list(a.classes_) == list(b.classes_), f"{len(a.classes_)} classes")
    for split in SPLITS:
        if both(f"{split}_metadata.csv"):
            a, b = pd.read_csv(new / f"{split}_metadata.csv"), pd.read_csv(old / f"{split}_metadata.csv")
            check(f"{split}_metadata.csv", a.equals(b), f"{len(a)} vs {len(b)} rows")

    for method in ("bow", "tfidf"):
        for version in VERSIONS:
            prefix = f"{method}_{version}"
            if both(f"{prefix}_vectorizer.joblib"):
                va, vb = joblib.load(new / f"{prefix}_vectorizer.joblib"), joblib.load(old / f"{prefix}_vectorizer.joblib")
                check(f"{prefix} vocabulary", va.vocabulary_ == vb.vocabulary_, f"{len(va.vocabulary_):,} terms")
            for split in SPLITS:
                if both(f"{prefix}_{split}.npz"):
                    A, B = load_npz(new / f"{prefix}_{split}.npz"), load_npz(old / f"{prefix}_{split}.npz")
                    same_shape = A.shape == B.shape
                    diff = float(abs(A - B).max()) if same_shape and A.nnz + B.nnz else 0.0
                    check(f"{prefix}_{split}", same_shape and diff < 1e-9, f"shape {A.shape}, max diff {diff:.2e}")

    for version in VERSIONS:
        for split in SPLITS:
            name = f"glove_{version}_{split}.npy"
            if both(name):
                A, B = np.load(new / name), np.load(old / name)
                ok = A.shape == B.shape and np.allclose(A, B, atol=1e-6)
                check(name, ok, f"shape {A.shape}")
            name = f"word2vec_{version}_{split}.npy"
            if both(name):
                A, B = np.load(new / name), np.load(old / name)
                check(name + " (shape only)", A.shape == B.shape, f"shape {A.shape}")
    for split in SPLITS:
        name = f"bert_{split}.npy"
        old_name = name if (old / name).exists() else f"minilm_raw_{split}.npy"   # 4-class folder name
        if both(name, old_name):
            A, B = np.load(new / name), np.load(old / old_name)
            diff = float(np.abs(A - B).max()) if A.shape == B.shape else float("inf")
            check(name, A.shape == B.shape and diff < 1e-4, f"shape {A.shape}, max diff {diff:.2e}")

    if skipped:
        print(f"\n(not compared - missing on one side: {len(skipped)} files)")
    if not results:
        print("Nothing to compare - check the two folder paths.")
        return 1
    ok = all(results)
    print("\nALL CHECKS PASSED - the Week 4/5 features are reproduced." if ok else
          "\nDIFFERENCES FOUND - do not reuse the Week 4/5 models before investigating.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
