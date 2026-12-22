# Scientific Limitation Auditor — pipeline

## Stage 1 · data preparation

```bash
pip install pandas scikit-learn scipy joblib spacy gensim sentence-transformers 
python -m spacy download en_core_web_sm

# (a) once: freeze the Qwen-annotated dataset
python src/make_annotated_dataset.py \
  --dataset <Drive>/processed/unified_limitation_dataset_clean.csv \
  --audit   <Drive>/quality_audit/no_limitation_llm_pilot.csv \
  --output  data/annotated_dataset.csv

# (b) preprocess + split (both text versions in one table). The Reproducibility class is dropped AFTER the
#     split (--drop-classes none keeps it): 10,853 -> 8,406 -> 8,382 rows, splits 5,055 / 1,687 / 1,640
python src/prepare_data.py --input data/annotated_dataset.csv --out-dir data/processed

# (c) check it reproduces the Week 4/5 corpus and splits
python src/verify_against_legacy.py \
  --processed data/processed/processed_corpus.csv \
  --legacy-raw   <Drive>/processed/corpus_preprocessed_qwen_clean.csv \
  --legacy-lemma <Drive>/processed/corpus_lemmatized_qwen_clean.csv \
  --legacy-splits-dir <Drive>/week4_features
```

`data/processed/processed_corpus.csv` columns: `passage_id, paper_id, title, source, section,
category, split, passage, clean_text, analysis_text` (not lemmatized) `, lemmatized_text,
clean_word_count, qwen_prediction`. Later stages must fit vectorizers/embeddings on
`split == "train"` only. Dropped rows are in `excluded_records.csv` with a reason.

## Stage 2 · features

```bash
# all five families (BoW, TF-IDF, Word2Vec, GloVe, MiniLM). --clean first deletes the feature files of earlier
# runs in that folder, so nothing stale is left (it needs all five families)
python src/features.py --corpus data/processed/processed_corpus.csv --out-dir data/features --device cuda --clean
python src/features.py --corpus data/processed/processed_corpus.csv --out-dir data/features --families minilm --device cuda

# check it reproduces the Week 4 files (same file names as before)
python src/verify_features_against_legacy.py --new data/features --legacy <Drive>/week4_features
```

Vectorizers and Word2Vec are fitted on `split == "train"` only; GloVe and MiniLM are pretrained.
Word2Vec uses one worker thread so it is reproducible (the notebook used four, which is not);
its vectors can therefore differ slightly from the old ones. `embedding_coverage.csv` reports how
many tokens each embedding actually covers.

## Stage 3 · models (4-class)

```bash
# representations x classifiers, class weights, tuning, final test evaluation (a few minutes)
python src/train_models.py --features-dir dataset/features --models-dir dataset/models --results-dir dataset/results --corpus dataset/processed/processed_corpus.csv

# add LightGBM on TF-IDF + SVD (slow: several minutes)
python src/train_models.py --features-dir dataset/features --models-dir dataset/models --results-dir dataset/results --stages lightgbm
```

Selected model: BoW (lemmatized) -> chi2 top-k -> balanced logistic regression, fitted on the training
split only. The test set is read only by the `final` stage. Results (`dataset/results/`):
`representation_comparison.csv`, `class_weight_comparison.csv`, `tuning.csv`, `best_params.json`,
`final_test_summary.json`, `final_test_classification_report.csv`, `final_test_confusion_matrix.csv`,
`final_test_predictions.csv`. `models/final_pipeline.joblib` is the single object for Week 6: it takes
*lemmatized* text (clean + lemmatize new text exactly like `prepare_data.py` first).
