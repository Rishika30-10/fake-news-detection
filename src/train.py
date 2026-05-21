"""
src/train.py
Trains 4 classifiers, evaluates them, prints a full console report,
saves best model + results JSON.

Run directly:  python src/train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings, json, pickle, time
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes     import MultinomialNB
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import (
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
)

from config.config import (
    RAW_DATA_PATH, MODEL_SAVE_PATH, RESULTS_JSON, REPORT_TXT,
    MODELS_DIR, REPORTS_DIR,
    RANDOM_SEED, TEST_SIZE, CV_FOLDS,
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
    MODEL_PARAMS,
)
from src.feature_engineering import enrich
from src.visualizer import generate_all


# ── Data ──────────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(RAW_DATA_PATH, index_col="id")
    df = enrich(df)
    X  = df["combined_clean"]          # cleaned text → TF-IDF
    y  = df["label_num"]
    return df, X, y


# ── Pipelines ─────────────────────────────────────────────────────────────
def build_pipelines() -> dict:
    common   = dict(stop_words="english", sublinear_tf=True,
                    max_features=TFIDF_MAX_FEATURES,
                    ngram_range=TFIDF_NGRAM_RANGE)
    nb_cfg   = dict(stop_words="english", max_features=8_000,
                    ngram_range=TFIDF_NGRAM_RANGE)
    tree_cfg = dict(stop_words="english", sublinear_tf=True,
                    max_features=5_000, ngram_range=(1, 1))
    p = MODEL_PARAMS
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**common)),
            ("clf",   LogisticRegression(**p["Logistic Regression"])),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**nb_cfg)),
            ("clf",   MultinomialNB(**p["Naive Bayes"])),
        ]),
        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(**tree_cfg)),
            ("clf",   RandomForestClassifier(**p["Random Forest"])),
        ]),
        "Gradient Boosting": Pipeline([
            ("tfidf", TfidfVectorizer(**tree_cfg)),
            ("clf",   GradientBoostingClassifier(**p["Gradient Boosting"])),
        ]),
    }


# ── Train & evaluate ──────────────────────────────────────────────────────
def train_and_evaluate(pipelines, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    results = {}
    sep = "═" * 62

    print(f"\n{sep}")
    print("  TRAINING & EVALUATION")
    print(sep)

    for name, model in pipelines.items():
        print(f"\n▶  {name}")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        acc    = accuracy_score(y_test, y_pred)
        auc    = roc_auc_score(y_test, y_prob)
        prec   = precision_score(y_test, y_pred, zero_division=0)
        rec    = recall_score(y_test, y_pred, zero_division=0)
        f1     = f1_score(y_test, y_pred, zero_division=0)
        report = classification_report(y_test, y_pred,
                                       target_names=["REAL", "FAKE"],
                                       output_dict=True)
        cv     = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
        cm     = confusion_matrix(y_test, y_pred)

        results[name] = dict(
            accuracy=acc, auc=auc,
            precision=prec, recall=rec, f1=f1,
            cv_mean=cv.mean(), cv_std=cv.std(),
            train_time=round(elapsed, 2),
            report=report,
            y_pred=y_pred.tolist(),
            y_prob=y_prob.tolist(),
            confusion=cm,
        )

        print(f"   {'Accuracy':<16}: {acc:.4f}")
        print(f"   {'AUC-ROC':<16}: {auc:.4f}")
        print(f"   {'Precision':<16}: {prec:.4f}")
        print(f"   {'Recall':<16}: {rec:.4f}")
        print(f"   {'F1-Score':<16}: {f1:.4f}")
        print(f"   {'CV-{} Acc'.format(CV_FOLDS):<16}: {cv.mean():.4f} ± {cv.std():.4f}")
        print(f"   {'Train time':<16}: {elapsed:.2f}s")
        print()
        print(classification_report(y_test, y_pred,
                                     target_names=["REAL", "FAKE"],
                                     digits=4))

    best_name  = max(results, key=lambda k: results[k]["auc"])
    best_model = pipelines[best_name]

    print(sep)
    print(f"  ★  Best model : {best_name}  "
          f"(AUC = {results[best_name]['auc']:.4f})")
    print(sep + "\n")
    return results, best_model, best_name, y_test


# ── Save artefacts ────────────────────────────────────────────────────────
def save_artifacts(results, best_model, best_name):
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    with open(MODEL_SAVE_PATH, "wb") as f:
        pickle.dump(best_model, f)
    print(f"[train] Model saved        → {MODEL_SAVE_PATH}")

    # JSON (drop numpy arrays)
    summary = {
        n: dict(
            accuracy   = round(results[n]["accuracy"],  4),
            auc        = round(results[n]["auc"],        4),
            precision  = round(results[n]["precision"],  4),
            recall     = round(results[n]["recall"],     4),
            f1         = round(results[n]["f1"],         4),
            cv_mean    = round(results[n]["cv_mean"],    4),
            cv_std     = round(results[n]["cv_std"],     4),
            train_time = results[n]["train_time"],
            report     = results[n]["report"],
        )
        for n in results
    }
    summary["best_model"] = best_name
    with open(RESULTS_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] Results JSON saved → {RESULTS_JSON}")

    # Plain-text evaluation report
    lines = ["FAKE NEWS DETECTION — EVALUATION REPORT", "=" * 60, ""]
    for name, r in results.items():
        lines.append(f"Model : {name}")
        lines.append(f"  Accuracy  : {r['accuracy']:.4f}")
        lines.append(f"  AUC-ROC   : {r['auc']:.4f}")
        lines.append(f"  Precision : {r['precision']:.4f}")
        lines.append(f"  Recall    : {r['recall']:.4f}")
        lines.append(f"  F1-Score  : {r['f1']:.4f}")
        lines.append(f"  CV-{CV_FOLDS} Acc  : {r['cv_mean']:.4f} ± {r['cv_std']:.4f}")
        lines.append(f"  Train time: {r['train_time']}s")
        lines.append("")
    lines.append(f"Best model: {best_name}")
    with open(REPORT_TXT, "w") as f:
        f.write("\n".join(lines))
    print(f"[train] Text report saved  → {REPORT_TXT}")


# ── Entry point ───────────────────────────────────────────────────────────
def run():
    print("\n[train] Loading & enriching data …")
    df, X, y = load_data()
    print(f"[train] {len(df)} articles — "
          f"{df['label'].value_counts().to_dict()}")
    print(f"[train] Features added: word_count, caps_ratio, "
          f"urgency_score, nlp_credibility_score, …")

    pipelines = build_pipelines()
    results, best_model, best_name, y_test = train_and_evaluate(
        pipelines, X, y
    )
    save_artifacts(results, best_model, best_name)
    generate_all(df, results, y_test, best_name)
    print("[train] ✓ Complete.\n")


if __name__ == "__main__":
    run()
