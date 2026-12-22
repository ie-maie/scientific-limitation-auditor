#!/usr/bin/env python3
"""
One-time step: freeze the Qwen-annotated dataset.

Merges the Qwen audit of the `no_limitation` passages (quality_audit/no_limitation_llm_pilot.csv)
into the labelled dataset (processed/unified_limitation_dataset_clean.csv) as a
`qwen_prediction` column, so that prepare_data.py needs a single input file.

Run it once, commit/back up the output, and treat it as frozen: the LLM labels are
paid, non-deterministic and model-dependent, so they are inputs, not pipeline steps.

Matching rule = notebook cell 188: (paper_id, NFKC-normalised, whitespace-collapsed,
case-folded passage text).

Usage
    python src/make_annotated_dataset.py \
        --dataset  <.../processed/unified_limitation_dataset_clean.csv> \
        --audit    <.../quality_audit/no_limitation_llm_pilot.csv> \
        --output   data/annotated_dataset.csv
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

VALID_PREDICTIONS = {"limitation", "no_limitation"}


def match_text(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", value).strip().casefold()


def make_keys(frame):
    return list(zip(frame["paper_id"].fillna("").astype(str).str.strip(),
                    frame["passage"].map(match_text)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.dataset)
    audit = pd.read_csv(args.audit)
    for name, frame, cols in (("dataset", df, ["paper_id", "passage", "category"]),
                              ("audit", audit, ["paper_id", "passage", "prediction"])):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} file is missing columns {missing}")
    if "qwen_prediction" in df.columns:
        raise ValueError("The dataset already has a qwen_prediction column; nothing to merge.")

    audit["prediction"] = audit["prediction"].astype(str).str.strip().str.lower()
    bad = ~audit["prediction"].isin(VALID_PREDICTIONS)
    if bad.any():
        raise ValueError(f"Unexpected audit predictions: {sorted(audit.loc[bad, 'prediction'].unique())[:5]}")

    audit_keys = make_keys(audit)
    if len(set(audit_keys)) != len(audit_keys):
        raise ValueError("The audit file contains duplicate (paper_id, passage) keys.")
    mapping = dict(zip(audit_keys, audit["prediction"]))

    dataset_keys = make_keys(df)
    dataset_key_set = set(dataset_keys)
    df["qwen_prediction"] = [mapping.get(k) for k in dataset_keys]

    # Audit rows that matched nothing in the dataset
    unmatched = audit.loc[[k not in dataset_key_set for k in audit_keys]]
    unmatched_flagged = unmatched[unmatched["prediction"] == "limitation"]
    if len(unmatched_flagged):
        raise ValueError(f"{len(unmatched_flagged)} Qwen-flagged audit rows match no dataset row "
                         "(the original run reported 0). Check that both files are the same version.")
    if len(unmatched):
        print(f"WARNING: {len(unmatched)} unflagged audit rows match no dataset row.")

    no_lim = df["category"].eq("no_limitation")
    not_audited = int((no_lim & df["qwen_prediction"].isna()).sum())
    if not_audited:
        print(f"WARNING: {not_audited} no_limitation rows have no Qwen prediction.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"rows: {len(df):,} | audit rows: {len(audit):,}")
    print("qwen_prediction:\n", df["qwen_prediction"].value_counts(dropna=False).to_string())
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
