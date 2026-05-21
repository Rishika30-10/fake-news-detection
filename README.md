# Fake News Detection
> A complete, professional NLP pipeline that classifies news articles as **REAL** or **FAKE**.

---

## Project Structure

```
fake_news_detection/
│
├── run.py                        ← Single entry-point (runs everything)
├── setup.py                      ← Installable package
├── requirements.txt
├── .gitignore
│
├── config/
│   └── config.py                 ← All paths, hyperparameters, plot colours
│
├── src/
│   ├── data_generator.py         ← Synthetic dataset (1,200 articles)
│   ├── preprocessor.py           ← Text cleaning + 12 hand-crafted features
│   ├── feature_engineering.py    ← Enriches DataFrame with NLP columns
│   ├── train.py                  ← 4 sklearn pipelines: TF-IDF → classifier
│   ├── evaluate.py               ← Detailed console evaluation report
│   ├── visualizer.py             ← 11 interactive plots (shown in console)
│   └── predict.py                ← Single article or batch CSV inference
│
├── data/
│   ├── fake_news_dataset.csv     ← Generated dataset
│   └── sample_articles.csv       ← 10 sample articles for batch demo
│
├── models/
│   └── best_model.pkl            ← Saved best model (auto-selected by AUC)
│
├── reports/
│   ├── model_results.json        ← Accuracy, AUC, F1, CV scores
│   └── evaluation_report.txt     ← Plain-text summary report
│
└── notebooks/
    └── fake_news_eda_and_modelling.ipynb   ← Full EDA + modelling notebook
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline  (generates data, trains, evaluates, shows 11 plots)
python run.py

# 3. Classify a single article
python src/predict.py --text "SHOCKING!! Government hiding truth about vaccines!!"

# 4. Batch classify a CSV  (must have a 'text' column)
python src/predict.py --batch data/sample_articles.csv

# 5. Interactive classifier
python src/predict.py

# 6. Print detailed evaluation report (no retraining needed)
python src/evaluate.py

# 7. Open the Jupyter notebook
jupyter notebook notebooks/fake_news_eda_and_modelling.ipynb
```

---

## Pipeline Flags

| Command | What it does |
|---------|-------------|
| `python run.py` | Full pipeline: generate → train → evaluate → 11 plots |
| `python run.py --skip-data` | Reuse existing CSV, re-train and re-plot |
| `python run.py --skip-train` | Skip training, show 11 plots from saved model |

---

## Modules

| File | Purpose |
|------|---------|
| `src/data_generator.py` | Template-based synthetic article generator |
| `src/preprocessor.py` | `clean(text)` + `extract_hand_features(text)` |
| `src/feature_engineering.py` | `enrich(df)` — adds 12 NLP columns to DataFrame |
| `src/train.py` | Builds 4 pipelines, trains, cross-validates, saves model |
| `src/evaluate.py` | Full report: dataset stats, feature means, MCC, top tokens |
| `src/visualizer.py` | 11 plots shown in console windows (no files saved) |
| `src/predict.py` | CLI for single, interactive, and batch prediction |

---

## 11 Plots (shown in console, close each to continue)

| # | Title | What it shows |
|---|-------|--------------|
| 01 | Label Distribution | Pie + bar of class balance |
| 02 | Category Breakdown | Articles per topic, split by label |
| 03 | Source Type | Stacked bar by source type |
| 04 | Credibility Score | Dataset credibility distribution |
| 05 | Linguistic Features | Exclamations, CAPS ratio, word count, urgency |
| 06 | Word Clouds | REAL vs FAKE vocabulary |
| 07 | Model Comparison | Accuracy vs AUC-ROC for all 4 models |
| 08 | ROC Curves | ROC for all models on same axes |
| 09 | Confusion Matrix | TP / TN / FP / FN for best model |
| 10 | CV Scores | 5-fold cross-validation with error bars |
| 11 | Precision/Recall/F1 | All three metrics per model |

---

## Models Trained

| Model | Vectoriser | Notes |
|-------|-----------|-------|
| Logistic Regression | TF-IDF 10k bigrams | Best generalist; most interpretable |
| Naive Bayes | TF-IDF 8k bigrams | Fastest; good baseline |
| Random Forest | TF-IDF 5k unigrams | Robust to noisy features |
| Gradient Boosting | TF-IDF 5k unigrams | Strongest on real-world datasets |

Best model is selected by AUC-ROC and saved to `models/best_model.pkl`.

---

## Hand-Crafted Features (`src/preprocessor.py`)

| Feature | Description |
|---------|-------------|
| `word_count` | Total word count |
| `char_count` | Total character count |
| `excl_count` | Number of `!` characters |
| `question_count` | Number of `?` characters |
| `caps_words` | Words fully in CAPS (>2 chars) |
| `caps_ratio` | Fraction of uppercase characters |
| `avg_word_len` | Mean word length |
| `has_url` | 1 if URL present, else 0 |
| `quote_count` | Number of `"` characters |
| `urgency_score` | Count of fake-news red-flag phrases |
| `nlp_credibility_score` | Count of real-news credibility phrases |

---

## Configuration (`config/config.py`)

| Setting | Default | Description |
|---------|---------|-------------|
| `N_REAL` | 600 | Real articles to generate |
| `N_FAKE` | 600 | Fake articles to generate |
| `TEST_SIZE` | 0.20 | Train/test split ratio |
| `CV_FOLDS` | 5 | Cross-validation folds |
| `TFIDF_MAX_FEATURES` | 10,000 | Vocabulary size |
| `TFIDF_NGRAM_RANGE` | (1, 2) | Unigrams + bigrams |

---

## Extending to Real Data

Replace `data/fake_news_dataset.csv` with any of:
- **LIAR** — 12k labelled political statements from PolitiFact
- **FakeNewsNet** — GossipCop + PolitiFact with social context
- **ISOT Fake News Dataset** — 23k articles from real and fake sources

Expected real-world accuracy: **85–95%** depending on dataset quality and model.

---

## PyCharm Setup

1. Open the `fake_news_detection/` folder in PyCharm
2. **File → Settings → Python Interpreter → Add → Virtualenv** → create new
3. Open the terminal in PyCharm and run `pip install -r requirements.txt`
4. Right-click `run.py` → **Run 'run'**

## GitHub Upload

```bash
git init
git add .
git commit -m "Initial commit: Fake News Detection project"
git remote add origin https://github.com/YOUR_USERNAME/fake-news-detection.git
git branch -M main
git push -u origin main
```
