#!/usr/bin/env python3
"""
Stage 2 - feature representations (Scientific Limitation Auditor).

Input
    processed_corpus.csv written by prepare_data.py (it already has a `split` column).

Output (--out-dir) - the SAME file names the Week 4/5 notebook produced, so the
modelling code keeps working unchanged:
    bow_{raw,lemmatized}_{train,validation,test}.npz     + bow_*_vectorizer.joblib
    tfidf_{raw,lemmatized}_{train,validation,test}.npz   + tfidf_*_vectorizer.joblib
    word2vec_{raw,lemmatized}_{split}.npy                + word2vec_{raw,lemmatized}.model
    glove_{raw,lemmatized}_{split}.npy
    bert_{split}.npy                                     (all-MiniLM-L6-v2, raw text)
    {train,validation,test}_metadata.csv, all_labels.csv, label_encoder.joblib
    traditional_representation_summary.csv, embedding_coverage.csv, feature_manifest.json

    raw        = `analysis_text`   (citations removed, NOT lemmatized)
    lemmatized = `lemmatized_text`

Leakage rule (enforced structurally): everything that is FITTED on data - the BoW/TF-IDF
vocabulary and IDF weights, and Word2Vec - only ever sees rows with split == "train".
GloVe and MiniLM are pretrained and fit nothing.

Families can be built separately (e.g. MiniLM later, on a GPU):
    python src/features.py --corpus data/processed/processed_corpus.csv \
        --out-dir data/features --families bow,tfidf,word2vec,glove,minilm

Rebuilding everything from a changed corpus (e.g. after a class was dropped): add --clean.
It first deletes the feature files this script wrote earlier in --out-dir (matrices, vectorizers,
Word2Vec models, metadata, label encoder, summaries) so nothing stale is left behind.
It only works together with all five families, and it never touches subfolders or other files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

SEED = 42
SPLITS = ("train", "validation", "test")
VERSIONS = {"raw": "analysis_text", "lemmatized": "lemmatized_text"}
FAMILIES = ("bow", "tfidf", "word2vec", "glove", "minilm")

# Parameters copied from the notebook (cells 190-193)
VECTORIZER_PARAMS = {"max_features": 20000, "ngram_range": (1, 2), "min_df": 2, "max_df": 0.95}
W2V_PARAMS = {"vector_size": 100, "window": 5, "min_count": 2, "sg": 1, "epochs": 10}
GLOVE_NAME = "glove-wiki-gigaword-100"
MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Everything this script writes (used by --clean)
CLEANABLE_PATTERNS = ("*.npz", "*.npy", "*.joblib", "*.model", "*_metadata.csv", "all_labels.csv",
                      "traditional_representation_summary.csv", "embedding_coverage.csv",
                      "feature_manifest.json")


def log(message=""):
    print(message, flush=True)


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def upsert_csv(path, rows, key):
    """Add/replace rows in a small summary CSV so partial re-runs don't drop other families."""
    new = pd.DataFrame(rows)
    if Path(path).exists():
        old = pd.read_csv(path)
        old = old[~old[key].isin(new[key])]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_corpus(path):
    df = pd.read_csv(path)
    required = ["passage_id", "paper_id", "category", "source", "split", "analysis_text", "lemmatized_text"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}. Was it written by prepare_data.py?")
    if df["passage_id"].duplicated().any():
        raise ValueError("passage_id is not unique.")
    unknown = set(df["split"].dropna().unique()) - set(SPLITS)
    if df["split"].isna().any() or unknown:
        raise ValueError(f"`split` must be one of {SPLITS} for every row (unexpected: {sorted(unknown)}).")

    df["analysis_text"] = df["analysis_text"].fillna("").astype(str)
    df["lemmatized_text"] = df["lemmatized_text"].fillna("").astype(str)
    df["category"] = df["category"].astype(str)

    # row positions per split, in corpus order (same order the notebook used)
    idx = {name: np.flatnonzero((df["split"] == name).to_numpy()) for name in SPLITS}
    for name, ix in idx.items():
        if len(ix) == 0:
            raise ValueError(f"No rows with split == '{name}'.")
    papers = {name: set(df.iloc[ix]["paper_id"].astype(str)) for name, ix in idx.items()}
    if (papers["train"] & papers["validation"]) or (papers["train"] & papers["test"]) \
            or (papers["validation"] & papers["test"]):
        raise ValueError("Paper leakage: a paper_id appears in more than one split.")
    return df, idx


def clean_output_dir(out):
    """Delete feature files written by an earlier run (files directly in `out` only)."""
    removed = 0
    for pattern in CLEANABLE_PATTERNS:
        for path in out.glob(pattern):
            if path.is_file():
                path.unlink()
                removed += 1
    return removed


def write_labels_and_metadata(df, idx, out):
    encoder = LabelEncoder().fit(df["category"])
    joblib.dump(encoder, out / "label_encoder.joblib")
    df[["passage_id", "paper_id", "category"]].to_csv(out / "all_labels.csv", index=False)
    for name, ix in idx.items():
        df.iloc[ix][["passage_id", "paper_id", "category", "source"]].to_csv(
            out / f"{name}_metadata.csv", index=False)
    return encoder


# ----------------------------------------------------------------------------
# Bag-of-words and TF-IDF (cell 190)
# ----------------------------------------------------------------------------
def build_sparse(df, idx, out, methods):
    summary = []
    for version, column in VERSIONS.items():
        texts = df[column].tolist()
        for method, Vectorizer in (("bow", CountVectorizer), ("tfidf", TfidfVectorizer)):
            if method not in methods:
                continue
            params = dict(VECTORIZER_PARAMS)
            if method == "tfidf":
                params["sublinear_tf"] = True
            vectorizer = Vectorizer(**params)
            prefix = f"{method}_{version}"
            log(f"Building {method.upper()} - {version}")

            # FIT on the training rows only
            X_train = vectorizer.fit_transform([texts[i] for i in idx["train"]])
            matrices = {
                "train": X_train,
                "validation": vectorizer.transform([texts[i] for i in idx["validation"]]),
                "test": vectorizer.transform([texts[i] for i in idx["test"]]),
            }
            for split, X in matrices.items():
                save_npz(out / f"{prefix}_{split}.npz", X)
            joblib.dump(vectorizer, out / f"{prefix}_vectorizer.joblib")
            summary.append({
                "representation": prefix,
                "vocabulary_size": len(vectorizer.vocabulary_),
                "feature_dimensions": X_train.shape[1],
                "train_nonzero": X_train.nnz,
                "train_sparsity": 1 - X_train.nnz / (X_train.shape[0] * X_train.shape[1]),
            })
            log(f"  vocabulary {len(vectorizer.vocabulary_):,} | train {X_train.shape}")
    upsert_csv(out / "traditional_representation_summary.csv", summary, "representation")
    return {m: dict(VECTORIZER_PARAMS, **({"sublinear_tf": True} if m == "tfidf" else {})) for m in methods}


# ----------------------------------------------------------------------------
# Averaged word vectors: Word2Vec (cell 191) and GloVe (cell 192)
# ----------------------------------------------------------------------------
def mean_vectors(texts, kv):
    """Mean of the vectors of the in-vocabulary whitespace tokens (lower-cased); a zero
    vector if there are none. Same behaviour as the notebook. Also returns coverage counts."""
    vectors = []
    tokens = hits = empty_docs = 0
    for text in texts:
        words = text.lower().split()
        word_vectors = [kv[word] for word in words if word in kv]
        tokens += len(words)
        hits += len(word_vectors)
        if word_vectors:
            vectors.append(np.mean(word_vectors, axis=0))
        else:
            empty_docs += 1
            vectors.append(np.zeros(kv.vector_size))
    return np.array(vectors, dtype=np.float32), {"tokens": tokens, "tokens_in_vocab": hits,
                                                 "docs": len(texts), "docs_without_any_vector": empty_docs}


def _save_embeddings(prefix, version, kv, df, idx, out, coverage_rows):
    column = VERSIONS[version]
    for split in SPLITS:
        X, cov = mean_vectors(df.iloc[idx[split]][column].tolist(), kv)
        np.save(out / f"{prefix}_{version}_{split}.npy", X)
        coverage_rows.append({
            "representation": f"{prefix}_{version}_{split}", **cov,
            "token_coverage": round(cov["tokens_in_vocab"] / max(cov["tokens"], 1), 4)})
        log(f"  {prefix} {version} {split}: {X.shape} | token coverage "
            f"{cov['tokens_in_vocab'] / max(cov['tokens'], 1):.1%}")


def build_word2vec(df, idx, out, seed=SEED, workers=1):
    """Trained on TRAIN rows only. workers=1 makes it bit-for-bit reproducible
    (several workers make the thread scheduling, and so the vectors, vary between runs)."""
    from gensim.models import Word2Vec

    coverage = []
    for version, column in VERSIONS.items():
        log(f"Training Word2Vec - {version} (workers={workers})")
        tokens = [t.lower().split() for t in df.iloc[idx["train"]][column]]
        model = Word2Vec(sentences=tokens, workers=workers, seed=seed, **W2V_PARAMS)
        model.save(str(out / f"word2vec_{version}.model"))
        _save_embeddings("word2vec", version, model.wv, df, idx, out, coverage)
    upsert_csv(out / "embedding_coverage.csv", coverage, "representation")
    return dict(W2V_PARAMS, workers=workers, seed=seed)


def load_glove(name=GLOVE_NAME):
    import gensim.downloader as api
    return api.load(name)


def build_glove(df, idx, out, glove):
    coverage = []
    for version in VERSIONS:
        log(f"GloVe - {version}")
        _save_embeddings("glove", version, glove, df, idx, out, coverage)
    upsert_csv(out / "embedding_coverage.csv", coverage, "representation")
    return {"pretrained": GLOVE_NAME}


# ----------------------------------------------------------------------------
# Sentence-BERT / MiniLM (cell 193)
# ----------------------------------------------------------------------------
def load_minilm(name=MINILM_NAME, device=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=device)


def build_minilm(df, idx, out, model, batch_size=32):
    for split in SPLITS:
        texts = df.iloc[idx[split]]["analysis_text"].fillna("").astype(str).tolist()
        log(f"Encoding {split} ({len(texts):,} passages) with MiniLM")
        embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                                  convert_to_numpy=True, normalize_embeddings=True)
        np.save(out / f"bert_{split}.npy", embeddings)
        log(f"  {split}: {embeddings.shape}")
    return {"pretrained": MINILM_NAME, "text": "analysis_text", "normalize_embeddings": True,
            "batch_size": batch_size}


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def update_manifest(out, corpus_path, corpus_sha, idx, built, versions):
    path = out / "feature_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"families": {}}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for family, params in built.items():
        manifest["families"][family] = {"params": params, "corpus_sha256": corpus_sha, "built_at": now}
    manifest["corpus_path"] = str(corpus_path)
    manifest["split_sizes"] = {name: int(len(ix)) for name, ix in idx.items()}
    manifest["versions"] = {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "pandas": pd.__version__,
                            "scikit-learn": sklearn.__version__, **versions}
    stale = [f for f, v in manifest["families"].items() if v["corpus_sha256"] != corpus_sha]
    if stale:
        log(f"WARNING: {stale} were built from a DIFFERENT corpus file than the one used now. "
            "Re-run them so every representation comes from the same data.")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run(corpus_path, out_dir, families, seed=SEED, w2v_workers=1, glove=None, minilm=None,
        minilm_batch_size=32, device=None, clean=False):
    """`glove` / `minilm` can be passed in (already loaded) - used by the tests."""
    out = Path(out_dir)
    if clean and set(families) != set(FAMILIES):
        raise ValueError("--clean deletes the old feature files, so it needs all five families "
                         f"({', '.join(FAMILIES)}); otherwise some representations would be missing.")
    out.mkdir(parents=True, exist_ok=True)
    df, idx = load_corpus(corpus_path)          # validate the input BEFORE deleting anything
    if clean:
        log(f"--clean: removed {clean_output_dir(out)} old feature file(s) from {out}")
    log(f"Corpus: {len(df):,} passages | " + ", ".join(f"{n} {len(ix):,}" for n, ix in idx.items()))
    write_labels_and_metadata(df, idx, out)

    built, versions = {}, {}
    sparse = [m for m in ("bow", "tfidf") if m in families]
    if sparse:
        built.update(build_sparse(df, idx, out, sparse))
    if "word2vec" in families:
        import gensim
        versions["gensim"] = gensim.__version__
        built["word2vec"] = build_word2vec(df, idx, out, seed=seed, workers=w2v_workers)
    if "glove" in families:
        glove = glove if glove is not None else load_glove()
        built["glove"] = build_glove(df, idx, out, glove)
    if "minilm" in families:
        import sentence_transformers
        versions["sentence-transformers"] = sentence_transformers.__version__
        minilm = minilm if minilm is not None else load_minilm(device=device)
        built["minilm"] = build_minilm(df, idx, out, minilm, minilm_batch_size)

    update_manifest(out, corpus_path, sha256_of(corpus_path), idx, built, versions)
    log(f"\nDONE - built {sorted(built)} -> {out}")
    return built


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="processed_corpus.csv from prepare_data.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help=f"comma-separated subset of: {', '.join(FAMILIES)} (default: all)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--w2v-workers", type=int, default=1,
                    help="1 = reproducible; more is faster but not bit-for-bit repeatable")
    ap.add_argument("--minilm-batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="e.g. cuda or cpu (MiniLM)")
    ap.add_argument("--clean", action="store_true",
                    help="delete the feature files from earlier runs first (needs all five families)")
    args = ap.parse_args(argv)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        ap.error(f"unknown families {unknown}; choose from {FAMILIES}")
    try:
        run(args.corpus, args.out_dir, families, seed=args.seed, w2v_workers=args.w2v_workers,
            minilm_batch_size=args.minilm_batch_size, device=args.device, clean=args.clean)
    except ValueError as error:
        ap.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
