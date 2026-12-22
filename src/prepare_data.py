#!/usr/bin/env python3
"""
Stage 1 - data preparation (Scientific Limitation Auditor).

Input
    One annotated dataset CSV, one row per passage, with the Qwen audit already
    merged in as `qwen_prediction` (see make_annotated_dataset.py).
    Columns: paper_id, title, passage, category, source, section, qwen_prediction

Output (in --out-dir)
    processed_corpus.csv         ONE table with both text versions (analysis_text =
                                 not lemmatized, lemmatized_text) and a `split` column
    excluded_records.csv         every dropped row with its exclusion_reason
    preprocessing_manifest.json  counts, parameters, library versions, input checksum
    cross_paper_duplicates.csv   (only if present) identical texts shared by several papers

Steps (same logic and order as the original notebook, cells 178-190):
    1. validate input        2. passage_id + whitespace/unicode normalisation
    3. drop checklist boilerplate   4. strip citation artifacts -> analysis_text
    5. drop passages Qwen flagged as limitations (they were labelled no_limitation)
    6. paper-grouped, stratified train/validation/test split (on ALL classes)
    6b. drop the "Reproducibility & Transparency" class AFTER the split (task is now 4-class):
        split membership of every other passage stays exactly as in the Week 4/5 notebook
    7. spaCy lemmatisation -> lemmatized_text

Usage
    python src/prepare_data.py --input data/annotated_dataset.csv --out-dir data/processed
    python src/prepare_data.py ... --drop-classes none        # keep all five classes
Re-running overwrites the files in --out-dir; nothing old is left behind.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

SEED = 42
SPACY_MODEL = "en_core_web_sm"
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_DROP_CLASSES = ("Reproducibility & Transparency",)

REQUIRED_COLUMNS = ["paper_id", "title", "passage", "category", "source", "section", "qwen_prediction"]
VALID_QWEN_VALUES = {"limitation", "no_limitation"}

# Counts documented in the Week 3/4 reports. If the frozen input snapshot changes
# (or a rule changes), the run fails loudly instead of silently producing a new corpus.
# Disable with --no-snapshot-checks when you intentionally change the data.
SNAPSHOT = {
    "input_rows": 10853,
    "category_counts": {
        "Data & Evaluation": 460,
        "Generalization & Scope": 644,
        "Methodology & Experimental Design": 974,
        "Reproducibility & Transparency": 334,
        "no_limitation": 8441,
    },
    "checklist_excluded": 552,
    "after_checklist": 10301,
    "qwen_excluded": 1895,
    "rows_before_class_drop": 8406,
    "papers_before_class_drop": 2555,
    "split_sizes_before_class_drop": {"train": 5068, "validation": 1691, "test": 1647},
    # after dropping "Reproducibility & Transparency" (only checked for that default setting)
    "final_rows": 8382,
    "final_category_counts": {
        "Data & Evaluation": 348,
        "Generalization & Scope": 633,
        "Methodology & Experimental Design": 855,
        "no_limitation": 6546,
    },
    "split_sizes": {"train": 5055, "validation": 1687, "test": 1640},
}


# ----------------------------------------------------------------------------
# Text functions (moved verbatim from the notebook: cells 180, 181, 182)
# ----------------------------------------------------------------------------
def normalize_text(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc" or ch in "\n\t")
    return re.sub(r"\s+", " ", text).strip()


def make_passage_id(paper_id, passage):
    key = f"{paper_id}\0{normalize_text(passage)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


checklist_patterns = {
    "limitations_prompt": r"did you describe the limitations",
    "potential_risks_prompt": r"did you discuss any potential risks",
    "abstract_introduction_prompt": r"do the abstract and introduction",
    "ai_writing_assistants_prompt": r"have you used ai writing assistants",
    "scientific_artifacts_prompt": r"did you use or create scientific artifacts",
    "artifact_creators_prompt": r"did you cite the creators of artifacts",
}


def matched_checklist_patterns(text):
    return [name for name, pattern in checklist_patterns.items() if re.search(pattern, text, flags=re.I)]


def remove_citation_artifacts(text):
    if pd.isna(text):
        return ""
    text = str(text)
    # Preserve visible Markdown link text; remove its target.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # URLs and DOI identifiers.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    text = re.sub(r"\bdoi\s*:\s*\S+", " ", text, flags=re.I)
    # Parenthetical author-year forms, e.g. (Smith et al., 2021), not arbitrary year-containing parentheses.
    text = re.sub(
        r"\(\s*[A-Z][A-Za-z'’-]+(?:\s+(?:et\s+al\.?|&|and)\s*[A-Z]?[A-Za-z'’-]*)?\s*,?\s*(?:19|20)\d{2}[a-z]?\s*\)",
        " ", text
    )
    # Narrative author-year forms.
    text = re.sub(
        r"\b[A-Z][A-Za-z'’-]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][A-Za-z'’-]+))\s*\((?:19|20)\d{2}[a-z]?\)",
        " ", text
    )
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"([,;:]){2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def lemmatize(texts, model_name=SPACY_MODEL, batch_size=64):
    """Lowercase lemmas; punctuation and whitespace tokens dropped; no stop-word removal
    (same behaviour as notebook cell 184)."""
    import spacy

    nlp = spacy.load(model_name, disable=["ner"])
    lemmas = []
    for doc in nlp.pipe(texts, batch_size=batch_size):
        lemmas.append(" ".join(
            token.lemma_.lower() for token in doc if not token.is_space and not token.is_punct
        ))
    return lemmas, nlp.meta


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def log(message=""):
    print(message, flush=True)


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def expect(name, observed, expected, enabled):
    """Fail if a documented snapshot number is not reproduced."""
    if enabled and observed != expected:
        raise ValueError(
            f"[snapshot check] {name}: expected {expected!r}, observed {observed!r}.\n"
            "The input data or a preprocessing rule changed. If that is intentional, "
            "re-run with --no-snapshot-checks and update SNAPSHOT."
        )


def load_annotated(path, snapshot):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input schema mismatch. Missing columns: {missing}")

    for col in ("paper_id", "passage", "category", "source"):
        blank = df[col].isna() | df[col].astype(str).str.strip().eq("")
        if blank.any():
            raise ValueError(f"{int(blank.sum())} missing/blank values in '{col}'.")

    dup = df.duplicated(["paper_id", "passage"], keep=False)
    if dup.any():
        raise ValueError(f"{int(dup.sum())} rows share a duplicate paper_id+passage. Resolve upstream.")

    source_conflicts = df.groupby("paper_id")["source"].nunique(dropna=False)
    if (source_conflicts > 1).any():
        raise ValueError(f"{int((source_conflicts > 1).sum())} paper_id values map to several sources.")

    qwen = df["qwen_prediction"]
    bad_qwen = qwen.notna() & ~qwen.isin(VALID_QWEN_VALUES)
    if bad_qwen.any():
        raise ValueError(f"Unexpected qwen_prediction values: {sorted(qwen[bad_qwen].unique())[:5]}")

    expect("input_rows", len(df), snapshot.get("input_rows"), bool(snapshot))
    expect("input category counts", df["category"].value_counts().to_dict(),
           snapshot.get("category_counts"), bool(snapshot))
    return df


def assign_splits(df, seed=SEED):
    """Paper-grouped, stratified 60/20/20 split (cell 190): outer 5-fold -> test,
    inner 4-fold on the rest -> validation. Returns a Series of split names."""
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["category"].astype(str))
    groups = df["paper_id"].astype(str).values

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, y, groups))

    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train_rel, val_rel = next(inner.split(df.iloc[trainval_idx], y[trainval_idx], groups[trainval_idx]))

    split = np.empty(len(df), dtype=object)
    split[trainval_idx[train_rel]] = "train"
    split[trainval_idx[val_rel]] = "validation"
    split[test_idx] = "test"

    assert not pd.isna(pd.Series(split)).any(), "Some rows were not assigned to a split."
    paper_sets = {name: set(groups[split == name]) for name in SPLIT_NAMES}
    assert not (paper_sets["train"] & paper_sets["validation"]), "Paper leakage: train/validation."
    assert not (paper_sets["train"] & paper_sets["test"]), "Paper leakage: train/test."
    assert not (paper_sets["validation"] & paper_sets["test"]), "Paper leakage: validation/test."
    return pd.Series(split, index=df.index, name="split")


def cross_paper_duplicates(df):
    """Identical passages that appear in several papers. Grouping by paper_id cannot
    keep these apart, so report how many end up on both sides of a split. Report only."""
    key = df["clean_text"].str.casefold()
    papers_per_text = df.groupby(key)["paper_id"].transform("nunique")
    splits_per_text = df.groupby(key)["split"].transform("nunique")
    shared = papers_per_text > 1
    straddling = shared & (splits_per_text > 1)
    report = df.loc[shared, ["passage_id", "paper_id", "category", "split", "clean_text"]].copy()
    stats = {
        "rows_in_cross_paper_duplicate_groups": int(shared.sum()),
        "distinct_duplicated_texts": int(key[shared].nunique()),
        "rows_whose_text_appears_in_several_splits": int(straddling.sum()),
    }
    return stats, report


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def prepare(df, seed=SEED, exclude_qwen=True, lemma_model=SPACY_MODEL, snapshot=None,
            drop_classes=DEFAULT_DROP_CLASSES):
    snapshot = snapshot or {}
    check = bool(snapshot)
    stats = {"input_rows": int(len(df))}
    excluded = []

    # 2. identifiers and normalisation
    df = df.copy()
    df["passage_id"] = [make_passage_id(p, t) for p, t in zip(df["paper_id"], df["passage"])]
    if df["passage_id"].duplicated().any():
        raise ValueError("passage_id is not unique. Investigate duplicate observations or hash collisions.")
    df["clean_text"] = df["passage"].map(normalize_text)
    if df["clean_text"].eq("").any():
        raise ValueError("Normalisation produced empty text; inspect source records.")
    df["clean_word_count"] = df["clean_text"].str.split().str.len()

    # 3. checklist boilerplate (ACL submission-form questions, not scientific text)
    matched = df["clean_text"].map(matched_checklist_patterns)
    is_checklist = matched.map(bool)
    excluded.append(df.loc[is_checklist].assign(
        exclusion_reason=matched[is_checklist].map(lambda names: "checklist:" + ";".join(names))))
    df = df.loc[~is_checklist].reset_index(drop=True)
    stats["checklist_excluded"] = int(is_checklist.sum())
    stats["after_checklist"] = int(len(df))
    stats["checklist_excluded_by_category"] = {
        str(k): int(v) for k, v in excluded[0]["category"].value_counts().items()}
    expect("checklist_excluded", stats["checklist_excluded"], snapshot.get("checklist_excluded"), check)
    expect("after_checklist", stats["after_checklist"], snapshot.get("after_checklist"), check)

    # 4. citation artifacts -> analysis_text (the NOT lemmatized version)
    df["analysis_text"] = df["clean_text"].map(remove_citation_artifacts)
    if df["analysis_text"].eq("").any():
        raise ValueError("Citation cleaning produced empty passages; review before proceeding.")
    stats["rows_changed_by_citation_cleaning"] = int((df["clean_text"] != df["analysis_text"]).sum())

    # 5. Qwen audit: no_limitation passages that Qwen flagged as limitations are label noise
    flagged = df["qwen_prediction"].eq("limitation")
    stats["qwen_flagged"] = int(flagged.sum())
    stats["qwen_exclusion_applied"] = bool(exclude_qwen)
    if exclude_qwen:
        excluded.append(df.loc[flagged].assign(exclusion_reason="qwen_flagged"))
        df = df.loc[~flagged].reset_index(drop=True)
    stats["qwen_excluded"] = int(flagged.sum()) if exclude_qwen else 0
    stats["rows_before_class_drop"] = int(len(df))
    stats["papers_before_class_drop"] = int(df["paper_id"].nunique())
    if exclude_qwen:
        expect("qwen_excluded", stats["qwen_excluded"], snapshot.get("qwen_excluded"), check)
        expect("rows_before_class_drop", stats["rows_before_class_drop"],
               snapshot.get("rows_before_class_drop"), check)
        expect("papers_before_class_drop", stats["papers_before_class_drop"],
               snapshot.get("papers_before_class_drop"), check)

    # 6. split on ALL classes (BEFORE any fitted representation, so later stages fit on train only)
    df["split"] = assign_splits(df, seed)
    stats["split_sizes_before_class_drop"] = {n: int((df["split"] == n).sum()) for n in SPLIT_NAMES}
    if exclude_qwen:
        expect("split_sizes_before_class_drop", stats["split_sizes_before_class_drop"],
               snapshot.get("split_sizes_before_class_drop"), check)

    # 6b. drop whole classes AFTER the split, so every remaining passage keeps its split
    drop_classes = tuple(drop_classes)
    stats["dropped_classes"] = list(drop_classes)
    if drop_classes:
        unknown = [c for c in drop_classes if c not in set(df["category"])]
        if unknown:
            raise ValueError(f"--drop-classes names that are not in the data: {unknown}")
        drop_mask = df["category"].isin(drop_classes)
        stats["rows_dropped_with_class"] = {c: int((df["category"] == c).sum()) for c in drop_classes}
        stats["rows_dropped_with_class_by_split"] = {
            n: int((drop_mask & (df["split"] == n)).sum()) for n in SPLIT_NAMES}
        excluded.append(df.loc[drop_mask].assign(
            exclusion_reason="dropped_class:" + df.loc[drop_mask, "category"]))
        df = df.loc[~drop_mask].reset_index(drop=True)

    stats["final_rows"] = int(len(df))
    stats["final_papers"] = int(df["paper_id"].nunique())
    stats["final_category_counts"] = {str(k): int(v) for k, v in df["category"].value_counts().items()}
    stats["final_source_counts"] = {str(k): int(v) for k, v in df["source"].value_counts().items()}
    stats["split_sizes"] = {n: int((df["split"] == n).sum()) for n in SPLIT_NAMES}
    stats["split_category_counts"] = {
        n: {str(k): int(v) for k, v in df.loc[df["split"] == n, "category"].value_counts().items()}
        for n in SPLIT_NAMES}
    if exclude_qwen and drop_classes == DEFAULT_DROP_CLASSES:
        expect("final_rows", stats["final_rows"], snapshot.get("final_rows"), check)
        expect("final_category_counts", stats["final_category_counts"],
               snapshot.get("final_category_counts"), check)
        expect("split_sizes", stats["split_sizes"], snapshot.get("split_sizes"), check)

    dup_stats, dup_report = cross_paper_duplicates(df)
    stats["cross_paper_duplicates"] = dup_stats

    # 7. lemmatised version, stored next to the plain one
    log(f"Lemmatising {len(df):,} passages with spaCy {lemma_model} ...")
    df["lemmatized_text"], spacy_meta = lemmatize(df["analysis_text"].tolist(), lemma_model)
    stats["spacy_model"] = f"{spacy_meta.get('name')} {spacy_meta.get('version')}"

    columns = ["passage_id", "paper_id", "title", "source", "section", "category", "split",
               "passage", "clean_text", "analysis_text", "lemmatized_text",
               "clean_word_count", "qwen_prediction"]
    return df[columns], pd.concat(excluded, ignore_index=True), dup_report, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="annotated dataset CSV (with qwen_prediction)")
    ap.add_argument("--out-dir", required=True, help="directory for the outputs")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--spacy-model", default=SPACY_MODEL)
    ap.add_argument("--keep-qwen-flagged", action="store_true",
                    help="do NOT drop Qwen-flagged passages (splits then differ from the Week 4/5 results)")
    ap.add_argument("--drop-classes", default=DEFAULT_DROP_CLASSES[0],
                    help='class name(s) to drop AFTER the split, comma-separated, or "none" to keep all '
                         f'classes (default: "{DEFAULT_DROP_CLASSES[0]}")')
    ap.add_argument("--no-snapshot-checks", action="store_true",
                    help="skip the documented-count checks (use when the data intentionally changed)")
    args = ap.parse_args(argv)

    snapshot = {} if args.no_snapshot_checks else SNAPSHOT
    drop_classes = () if args.drop_classes.strip().lower() == "none" else tuple(
        c.strip() for c in args.drop_classes.split(",") if c.strip())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Input: {args.input}")
    df = load_annotated(args.input, snapshot)
    corpus, excluded, dup_report, stats = prepare(
        df, seed=args.seed, exclude_qwen=not args.keep_qwen_flagged,
        lemma_model=args.spacy_model, snapshot=snapshot, drop_classes=drop_classes)

    corpus.to_csv(out_dir / "processed_corpus.csv", index=False)
    excluded.to_csv(out_dir / "excluded_records.csv", index=False)
    dup_path = out_dir / "cross_paper_duplicates.csv"
    if len(dup_report):
        dup_report.to_csv(dup_path, index=False)
    elif dup_path.exists():
        dup_path.unlink()                      # never leave a stale report from an older run

    manifest = {
        "input_path": str(args.input),
        "input_sha256": sha256_of(args.input),
        "seed": args.seed,
        "snapshot_checks": bool(snapshot),
        "lemmatization": f"spaCy {args.spacy_model}; lowercase lemmas; punctuation/whitespace tokens "
                         "removed; no stop-word removal",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        **stats,
    }
    (out_dir / "preprocessing_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log("\nDONE")
    dropped = sum(stats.get("rows_dropped_with_class", {}).values())
    log(f"  rows: {stats['input_rows']:,} -> checklist -{stats['checklist_excluded']:,}"
        f" -> qwen -{stats['qwen_excluded']:,} -> {stats['rows_before_class_drop']:,}"
        f" -> dropped class(es) -{dropped:,} -> {stats['final_rows']:,}")
    log(f"  papers: {stats['final_papers']:,} | splits: {stats['split_sizes']}")
    dups = stats["cross_paper_duplicates"]
    log(f"  cross-paper duplicate texts: {dups['rows_in_cross_paper_duplicate_groups']:,} rows "
        f"({dups['rows_whose_text_appears_in_several_splits']:,} in several splits)")
    log(f"  written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
