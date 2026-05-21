# ─────────────────────────────────────────────────────────
#  config/config.py  –  Central project configuration
# ─────────────────────────────────────────────────────────
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Paths ─────────────────────────────────────────────────
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")

RAW_DATA_PATH   = os.path.join(DATA_DIR,    "fake_news_dataset.csv")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR,  "best_model.pkl")
RESULTS_JSON    = os.path.join(REPORTS_DIR, "model_results.json")
REPORT_TXT      = os.path.join(REPORTS_DIR, "evaluation_report.txt")

# ── Dataset ───────────────────────────────────────────────
N_REAL       = 600
N_FAKE       = 600
RANDOM_SEED  = 42
TEST_SIZE    = 0.20

# ── TF-IDF ───────────────────────────────────────────────
TFIDF_MAX_FEATURES = 10_000
TFIDF_NGRAM_RANGE  = (1, 2)

# ── Models ───────────────────────────────────────────────
CV_FOLDS = 5

MODEL_PARAMS = {
    "Logistic Regression": dict(C=1.0, max_iter=1000, random_state=RANDOM_SEED),
    "Naive Bayes":         dict(alpha=0.1),
    "Random Forest":       dict(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1),
    "Gradient Boosting":   dict(n_estimators=150, learning_rate=0.1, random_state=RANDOM_SEED),
}

# ── Plot colours (dark theme) ─────────────────────────────
DARK   = "#0d1117"
PANEL  = "#161b22"
ACCENT = "#58a6ff"
GREEN  = "#3fb950"
RED    = "#f85149"
YELLOW = "#e3b341"
PURPLE = "#bc8cff"
WHITE  = "#e6edf3"
MUTED  = "#8b949e"
PALETTE = [ACCENT, GREEN, YELLOW, PURPLE]

# ── NLP ───────────────────────────────────────────────────
STOP_WORDS_EXTRA = {
    "the", "and", "to", "of", "a", "in", "is", "it",
    "that", "this", "for", "with", "was", "are", "on",
    "at", "by", "an", "be", "as", "or", "but", "not",
}
