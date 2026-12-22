#!/usr/bin/env python3
"""
Check that the new pipeline reproduces what the notebook produced, so the Week 4/5
results stay valid. Compares processed_corpus.csv with the legacy files row by row.

Usage
    python src/verify_against_legacy.py \
        --processed    data/processed/processed_corpus.csv \
        --legacy-raw   <.../processed/corpus_preprocessed_qwen_clean.csv> \
        --legacy-lemma <.../processed/corpus_lemmatized_qwen_clean.csv> \
        --legacy-splits-dir <.../week4_features>      # train/validation/test_metadata.csv

Exit code 0 = everything identical, 1 = at least one difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SPLIT_NAMES = ("train", "validation", "test")


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--legacy-raw", required=True)
    ap.add_argument("--legacy-lemma", required=True)
    ap.add_argument("--legacy-splits-dir", default=None)
    ap.add_argument("--drop-classes", default="Reproducibility & Transparency",
                    help='class(es) the new pipeline dropped, comma-separated, or "none"; the legacy 5-class '
                         "files are filtered the same way before comparing (default: Reproducibility & Transparency)")
    args = ap.parse_args(argv)
    dropped = [] if args.drop_classes.strip().lower() == "none" else [
        c.strip() for c in args.drop_classes.split(",") if c.strip()]

    new = pd.read_csv(args.processed)
    raw = pd.read_csv(args.legacy_raw)
    lem = pd.read_csv(args.legacy_lemma)
    if dropped:
        raw = raw[~raw["category"].isin(dropped)].reset_index(drop=True)
        lem = lem[~lem["category"].isin(dropped)].reset_index(drop=True)
        print(f"(legacy files filtered: {dropped} removed, as the new pipeline does)")
    results = []

    results.append(report("row count", len(new) == len(raw) == len(lem),
                          f"new={len(new)}, legacy raw={len(raw)}, legacy lemma={len(lem)}"))
    same_len = len(new) == len(raw) == len(lem)
    if same_len:
        results.append(report("passage_id order", new["passage_id"].equals(raw["passage_id"])))
        for col in ("paper_id", "category"):
            results.append(report(f"{col} identical", new[col].astype(str).equals(raw[col].astype(str))))
        for label, left, right in (("analysis_text (not lemmatized)", new["analysis_text"], raw["analysis_text"]),
                                   ("lemmatized_text", new["lemmatized_text"], lem["lemmatized_text"])):
            diff = (left.fillna("").astype(str) != right.fillna("").astype(str))
            results.append(report(f"{label} identical", not diff.any(), f"{int(diff.sum())} rows differ"))
            if diff.any():
                i = diff.idxmax()
                print(f"    first difference at row {i}:\n    new   : {str(left[i])[:150]}\n    legacy: {str(right[i])[:150]}")

    if args.legacy_splits_dir:
        folder = Path(args.legacy_splits_dir)
        legacy_split = pd.concat(
            [pd.read_csv(folder / f"{n}_metadata.csv").query("category not in @dropped")[["passage_id"]].assign(split=n)
             for n in SPLIT_NAMES])
        merged = new[["passage_id", "split"]].merge(legacy_split, on="passage_id", how="outer",
                                                    suffixes=("_new", "_legacy"), indicator=True)
        only = merged["_merge"] != "both"
        diff = (merged["split_new"] != merged["split_legacy"]) & ~only
        results.append(report("same passages in the splits", not only.any(), f"{int(only.sum())} unmatched ids"))
        results.append(report("same split assignment", not diff.any(), f"{int(diff.sum())} passages moved"))

    ok = all(results)
    print("\nALL CHECKS PASSED - the Week 4/5 results remain valid." if ok else
          "\nDIFFERENCES FOUND - do not reuse the Week 4/5 features/models before investigating.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
