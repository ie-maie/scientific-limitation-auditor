#!/usr/bin/env python3
"""
Stage 3 - modelling and evaluation, 4-class (Scientific Limitation Auditor).

Input
    --features-dir : the folder written by features.py (matrices, metadata, label encoder)

Stages (same experiments and parameters as notebook v5, cells 224-255)
    representations  every representation x classifier on the validation set       (224-232, 236)
    weights          BoW-lemmatized logistic regression: none / balanced / moderate / mild weights (238-240)
    tuning           C on all features -> number of chi2-selected features k -> C again       (246-251)
    lightgbm         LightGBM on TF-IDF -> SVD(300): SLOW (minutes), off by default          (234-235)
    final            fit on TRAIN only, evaluate ONCE on the test set, save the pipeline       (255-257)

The TEST set is read only by the `final` stage; every choice is made on validation.

Final model (what the tuning stage selects on the real data)
    BoW on lemmatized text -> SelectKBest(chi2, k=5000) -> LogisticRegression(C=0.01, balanced)
    It is trained on the training split only, as in the notebook (cell 255).

Week 6: models/final_pipeline.joblib is ONE object - vectorizer + selector + classifier. It takes
*lemmatized* text, so the API must clean and lemmatize new text exactly like prepare_data.py does
(normalize_text -> remove_citation_artifacts -> spaCy lemmatize) before calling it.

Usage
    python src/train_models.py --features-dir dataset/features \
        --models-dir dataset/models --results-dir dataset/results --corpus dataset/processed/processed_corpus.csv
    python src/train_models.py ... --stages lightgbm        # opt in to the slow one
Re-running overwrites the result files; nothing old is left behind.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
DROPPED_CLASS = "Reproducibility & Transparency"
DEFAULT_FINAL = {"k": 5000, "C": 0.01}            # what the notebook selected
C_FULL = [0.01, 0.1, 0.5, 1, 2, 5, 10]            # cell 246
K_GRID = [1000, 2000, 3000, 4000, 5000, 10000, 15000]   # cells 248 + 250
C_SELECTED = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]       # cell 251
SVD_COMPONENTS = 300
DEFAULT_STAGES = ("representations", "weights", "tuning", "final")
ALL_STAGES = ("representations", "weights", "tuning", "lightgbm", "final")


def log(message=""):
    print(message, flush=True)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class Data:
    """Train and validation only - the test set is loaded by the final stage."""

    def __init__(self, feature_dir):
        self.dir = Path(feature_dir)
        self.encoder = joblib.load(self.dir / "label_encoder.joblib")
        self.class_names = list(self.encoder.classes_)
        meta = {s: pd.read_csv(self.dir / f"{s}_metadata.csv") for s in ("train", "validation")}
        self.y_train = self.encoder.transform(meta["train"]["category"])
        self.y_val = self.encoder.transform(meta["validation"]["category"])
        self._cache = {}
        log(f"Loaded labels | train {len(self.y_train):,} | validation {len(self.y_val):,} | "
            f"classes {self.class_names}")

    @staticmethod
    def _file(name, split):
        if name.startswith(("bow_", "tfidf_")):
            return f"{name}_{split}.npz"
        if name == "minilm":
            return f"bert_{split}.npy"
        return f"{name}_{split}.npy"            # word2vec_raw, glove_lemmatized, ...

    def matrix(self, name, split):
        path = self.dir / self._file(name, split)
        return load_npz(path) if path.suffix == ".npz" else np.load(path)

    def features(self, name):
        """(X_train, X_validation), loaded once and checked against the labels."""
        if name not in self._cache:
            X_train, X_val = self.matrix(name, "train"), self.matrix(name, "validation")
            assert X_train.shape[0] == len(self.y_train), f"{name}: train rows do not match the metadata"
            assert X_val.shape[0] == len(self.y_val), f"{name}: validation rows do not match the metadata"
            assert X_train.shape[1] == X_val.shape[1], f"{name}: train/validation dimensions differ"
            self._cache[name] = (X_train, X_val)
        return self._cache[name]


def score(y_true, y_pred, class_names):
    labels = np.arange(len(class_names))
    row = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    row.update({f"f1 | {name}": value for name, value in zip(class_names, per_class)})
    return row


def fit_and_score(model, Xtr, ytr, Xv, yv, class_names):
    start = time.perf_counter()
    model.fit(Xtr, ytr)
    training_time = time.perf_counter() - start
    return score(yv, model.predict(Xv), class_names), training_time


def upsert_csv(path, rows, keys, sort_by=None):
    """Add or replace rows (matched on `keys`) so that running one stage never drops another's rows."""
    new = pd.DataFrame(rows)
    if Path(path).exists():
        old = pd.read_csv(path)
        marker = old[keys].astype(str).agg("|".join, axis=1).isin(new[keys].astype(str).agg("|".join, axis=1))
        new = pd.concat([old[~marker], new], ignore_index=True)
    if sort_by:
        new = new.sort_values(sort_by, ascending=False)
    new.to_csv(path, index=False)
    return new.reset_index(drop=True)


def show(df, columns):
    log(df[columns].round(4).to_string(index=False))


# ----------------------------------------------------------------------------
# Stage: representations (cells 224-232, 236)
# ----------------------------------------------------------------------------
def experiments():
    lr = lambda: LogisticRegression(max_iter=2000, random_state=SEED)
    nb = lambda: MultinomialNB()
    svc = lambda: LinearSVC(C=1.0, random_state=SEED)
    svc_bow = lambda: LinearSVC(C=1.0, max_iter=10000, random_state=SEED)
    mlp = lambda: MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", alpha=1e-4,
                                batch_size=64, learning_rate_init=0.001, max_iter=200, random_state=SEED)
    items = []
    for version in ("raw", "lemmatized"):
        items += [
            (f"TF-IDF ({version})", f"tfidf_{version}", "Logistic Regression", lr),
            (f"BoW ({version})", f"bow_{version}", "Multinomial NB", nb),
            (f"TF-IDF ({version})", f"tfidf_{version}", "Linear SVM", svc),
            (f"Word2Vec ({version})", f"word2vec_{version}", "Logistic Regression", lr),
            (f"GloVe ({version})", f"glove_{version}", "Logistic Regression", lr),
            (f"BoW ({version})", f"bow_{version}", "Linear SVM", svc_bow),
            (f"BoW ({version})", f"bow_{version}", "Logistic Regression", lr),
            (f"TF-IDF ({version})", f"tfidf_{version}", "Multinomial NB", nb),
        ]
    items += [
        ("MiniLM (raw)", "minilm", "Logistic Regression", lr),
        ("MiniLM (raw)", "minilm", "MLP (256-128)", mlp),
    ]
    return items


def stage_representations(d, results_dir):
    log("\n=== representations x classifiers (validation set) ===")
    rows = []
    for representation, feature, classifier, build in experiments():
        if not (d.dir / d._file(feature, "train")).exists():
            log(f"  skipped {representation} + {classifier}: {d._file(feature, 'train')} not found")
            continue
        Xtr, Xv = d.features(feature)
        log(f"Training {representation} + {classifier}")
        row, seconds = fit_and_score(build(), Xtr, d.y_train, Xv, d.y_val, d.class_names)
        rows.append({"representation": representation, "classifier": classifier, **row,
                     "training_time_sec": seconds})
    table = upsert_csv(results_dir / "representation_comparison.csv", rows,
                       ["representation", "classifier"], sort_by="macro_f1")
    show(table, ["representation", "classifier", "accuracy", "macro_f1", "weighted_f1"])


# ----------------------------------------------------------------------------
# Stage: weights (cells 238-240)
# ----------------------------------------------------------------------------
def stage_weights(d, results_dir):
    log("\n=== class-weight schemes: BoW (lemmatized) + logistic regression ===")
    Xtr, Xv = d.features("bow_lemmatized")
    classes = np.unique(d.y_train)
    balanced = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=d.y_train)))
    log("Balanced weights (training labels only): " +
        ", ".join(f"{d.class_names[c]} {w:.3f}" for c, w in balanced.items()))
    schemes = {
        "No weights": None,          # not "None": pandas would read that label back as a missing value
        "Balanced": balanced,
        "Moderate (sqrt)": {c: np.sqrt(w) for c, w in balanced.items()},
        "Mild ((1+w)/2)": {c: (1 + w) / 2 for c, w in balanced.items()},
    }
    rows = []
    for name, weights in schemes.items():
        model = LogisticRegression(max_iter=2000, class_weight=weights, random_state=SEED)
        row, seconds = fit_and_score(model, Xtr, d.y_train, Xv, d.y_val, d.class_names)
        rows.append({"weights": name, **row, "training_time_sec": seconds})
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    table.to_csv(results_dir / "class_weight_comparison.csv", index=False)
    show(table, ["weights", "accuracy", "macro_f1", "weighted_f1"])


# ----------------------------------------------------------------------------
# Stage: tuning (cells 246-251)
# ----------------------------------------------------------------------------
def stage_tuning(d, results_dir):
    log("\n=== tuning on the validation set: C -> k -> C ===")
    Xtr, Xv = d.features("bow_lemmatized")
    n_features = Xtr.shape[1]
    rows = []

    def logistic(C):
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)

    def run(step, C, k=None):
        if k is None:
            A, B = Xtr, Xv
        else:
            selector = SelectKBest(score_func=chi2, k=k)
            A, B = selector.fit_transform(Xtr, d.y_train), selector.transform(Xv)    # fit on train only
        row, seconds = fit_and_score(logistic(C), A, d.y_train, B, d.y_val, d.class_names)
        rows.append({"step": step, "k": n_features if k is None else k, "C": C,
                     "macro_f1": row["macro_f1"], "accuracy": row["accuracy"], "training_time_sec": seconds})
        return row["macro_f1"]

    def best_of(values, evaluate):
        best_value, best_score = None, -1
        for value in values:
            result = evaluate(value)
            if result > best_score:                      # strict '>': first best wins, as in the notebook
                best_value, best_score = value, result
        return best_value, best_score

    best_C, _ = best_of(C_FULL, lambda C: run("1: C on all features", C))
    ks = [k for k in K_GRID if k <= n_features] or [n_features]
    if len(ks) < len(K_GRID):
        log(f"  (only {n_features:,} features exist, so k is limited to {ks})")
    best_k, _ = best_of(ks, lambda k: run(f"2: k selected features (C={best_C})", best_C, k))
    best_C, best_score = best_of(C_SELECTED, lambda C: run(f"3: C with k={best_k}", C, best_k))

    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "tuning.csv", index=False)
    (results_dir / "best_params.json").write_text(json.dumps(
        {"k": int(best_k), "C": best_C, "validation_macro_f1": best_score}, indent=2))
    log(f"Selected: k={best_k}, C={best_C} | validation macro-F1 {best_score:.4f}")
    for step, group in table.groupby("step", sort=False):
        log(f"\n{step}")
        show(group.sort_values("macro_f1", ascending=False), ["k", "C", "macro_f1", "accuracy"])


# ----------------------------------------------------------------------------
# Stage: lightgbm (cells 234-235) - slow, off by default
# ----------------------------------------------------------------------------
def stage_lightgbm(d, results_dir):
    from lightgbm import LGBMClassifier
    from sklearn.decomposition import TruncatedSVD
    from sklearn.utils.class_weight import compute_sample_weight

    log("\n=== LightGBM on TF-IDF (lemmatized) -> SVD  (slow: several minutes) ===")
    Xtr, Xv = d.features("tfidf_lemmatized")
    svd = TruncatedSVD(n_components=min(SVD_COMPONENTS, Xtr.shape[1] - 1), random_state=SEED)
    Str, Sv = svd.fit_transform(Xtr), svd.transform(Xv)          # SVD fitted on train only
    model = LGBMClassifier(objective="multiclass", n_estimators=300, learning_rate=0.05, num_leaves=31,
                           max_depth=-1, random_state=SEED, n_jobs=-1, verbosity=-1)
    start = time.perf_counter()
    model.fit(Str, d.y_train, sample_weight=compute_sample_weight("balanced", y=d.y_train))
    seconds = time.perf_counter() - start
    row = score(d.y_val, model.predict(Sv), d.class_names)
    table = upsert_csv(results_dir / "representation_comparison.csv",
                       [{"representation": f"TF-IDF (lemmatized) + SVD({svd.n_components})",
                         "classifier": "LightGBM (balanced sample weights)", **row,
                         "training_time_sec": seconds}],
                       ["representation", "classifier"], sort_by="macro_f1")
    log(f"  macro-F1 {row['macro_f1']:.4f} | {seconds:.0f}s")
    show(table, ["representation", "classifier", "accuracy", "macro_f1"])


# ----------------------------------------------------------------------------
# Stage: final (cell 255) - the only stage that touches the test set
# ----------------------------------------------------------------------------
def final_params(results_dir):
    path = results_dir / "best_params.json"
    if path.exists():
        p = json.loads(path.read_text())
        return {"k": int(p["k"]), "C": p["C"]}, "from the tuning stage"
    return dict(DEFAULT_FINAL), "the notebook's choice (tuning stage not run)"


def stage_final(feature_dir, models_dir, results_dir, corpus_path=None):
    log("\n=== final model: fit on train, evaluate ONCE on test ===")
    f = Path(feature_dir)
    encoder = joblib.load(f / "label_encoder.joblib")
    meta = {s: pd.read_csv(f / f"{s}_metadata.csv") for s in ("train", "test")}
    X_train, X_test = load_npz(f / "bow_lemmatized_train.npz"), load_npz(f / "bow_lemmatized_test.npz")
    y_train, y_test = meta["train"]["category"].to_numpy(), meta["test"]["category"].to_numpy()
    assert X_train.shape[0] == len(y_train) and X_test.shape[0] == len(y_test), "matrices and metadata differ"

    params, source = final_params(results_dir)
    k = min(params["k"], X_train.shape[1])
    log(f"Parameters k={k}, C={params['C']} ({source})")

    selector = SelectKBest(score_func=chi2, k=k)
    X_train_sel = selector.fit_transform(X_train, y_train)          # selector fitted on train only
    model = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=2000, random_state=SEED)
    start = time.time()
    model.fit(X_train_sel, y_train)
    training_time = time.time() - start

    y_pred = model.predict(selector.transform(X_test))
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    report = classification_report(y_test, y_pred, labels=encoder.classes_, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(results_dir / "final_test_classification_report.csv")
    cm = confusion_matrix(y_test, y_pred, labels=encoder.classes_)
    pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_).to_csv(
        results_dir / "final_test_confusion_matrix.csv")
    pd.DataFrame({"passage_id": meta["test"]["passage_id"], "true": y_test, "predicted": y_pred}).to_csv(
        results_dir / "final_test_predictions.csv", index=False)
    (results_dir / "final_test_summary.json").write_text(json.dumps({
        "model": "BoW (lemmatized) + chi2 selection + balanced Logistic Regression",
        "k_selected_features": k, "C": params["C"], "classes": list(encoder.classes_),
        "accuracy": accuracy, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
        "training_time_seconds": training_time, "test_passages": int(len(y_test)),
    }, indent=4))

    vectorizer = joblib.load(f / "bow_lemmatized_vectorizer.joblib")
    assert len(vectorizer.vocabulary_) == X_train.shape[1], "vectorizer does not match the saved matrices"
    pipeline = Pipeline([("bow", vectorizer), ("select", selector), ("classifier", model)])
    joblib.dump({"pipeline": pipeline, "classes": list(model.classes_),
                 "input": "lemmatized_text: normalize_text -> remove_citation_artifacts -> spaCy lemmatize "
                          "(prepare_data.py), then this pipeline"},
                models_dir / "final_pipeline.joblib")

    if corpus_path:                                    # safety check for the Week 6 object
        corpus = pd.read_csv(corpus_path).set_index("passage_id").loc[meta["test"]["passage_id"]]
        texts = corpus["lemmatized_text"].fillna("").astype(str).tolist()
        same = bool((pipeline.predict(texts) == y_pred).all())
        log(f"Pipeline check on the test texts: {'identical predictions' if same else 'MISMATCH'}")
        if not same:
            raise RuntimeError("final_pipeline.joblib does not reproduce the feature-based predictions.")

    log("\nFINAL TEST RESULTS")
    log(f"  accuracy {accuracy:.4f} | macro-F1 {macro_f1:.4f} | weighted-F1 {weighted_f1:.4f}")
    show(report_df.reset_index().rename(columns={"index": "class"}),
         ["class", "precision", "recall", "f1-score", "support"])


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES),
                    help=f"comma-separated subset of: {', '.join(ALL_STAGES)} "
                         f"(default: {', '.join(DEFAULT_STAGES)}; lightgbm is slow, so opt in)")
    ap.add_argument("--corpus", default=None,
                    help="processed_corpus.csv - optional, lets the final stage verify final_pipeline.joblib")
    args = ap.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = sorted(set(stages) - set(ALL_STAGES))
    if unknown:
        ap.error(f"unknown stages {unknown}; choose from {ALL_STAGES}")
    classes = list(joblib.load(Path(args.features_dir) / "label_encoder.joblib").classes_)
    if DROPPED_CLASS in classes:
        ap.error(f"these features still contain {DROPPED_CLASS!r}. This is the 4-class modelling stage: "
                 "re-run prepare_data.py and then features.py --clean first.")

    models_dir, results_dir = Path(args.models_dir), Path(args.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    d = Data(args.features_dir) if set(stages) & {"representations", "weights", "tuning", "lightgbm"} else None
    for stage in ALL_STAGES:                           # always in a sensible order
        if stage not in stages:
            continue
        if stage == "representations":
            stage_representations(d, results_dir)
        elif stage == "weights":
            stage_weights(d, results_dir)
        elif stage == "tuning":
            stage_tuning(d, results_dir)
        elif stage == "lightgbm":
            stage_lightgbm(d, results_dir)
        elif stage == "final":
            stage_final(args.features_dir, models_dir, results_dir, args.corpus)
    log(f"\nDONE - models in {models_dir}, results in {results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
