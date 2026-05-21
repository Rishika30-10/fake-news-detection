"""
src/evaluate.py
Loads the saved model + test split and prints a rich evaluation report
to the console — no training required.

Run directly:  python src/evaluate.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score,
    confusion_matrix, classification_report,
    matthews_corrcoef, balanced_accuracy_score,
)

from config.config import (
    RAW_DATA_PATH, MODEL_SAVE_PATH, RESULTS_JSON,
    TEST_SIZE, RANDOM_SEED,
)
from src.feature_engineering import enrich


SEP  = "═" * 62
SEP2 = "─" * 62


def _load():
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(
            "No model found. Run  python run.py  first."
        )
    df = pd.read_csv(RAW_DATA_PATH, index_col="id")
    df = enrich(df)

    X, y = df["combined_clean"], df["label_num"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    with open(MODEL_SAVE_PATH, "rb") as f:
        model = pickle.load(f)
    with open(RESULTS_JSON) as f:
        summary = json.load(f)

    return model, X_test, y_test, summary, df


def _bar(val, width=30, fill="█", empty="░"):
    n = int(round(val * width))
    return fill * n + empty * (width - n)


def run():
    print(f"\n{SEP}")
    print("  FAKE NEWS DETECTION — EVALUATION REPORT")
    print(SEP)

    model, X_test, y_test, summary, df = _load()
    best_name = summary.get("best_model", "—")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_test, y_pred)
    bal  = balanced_accuracy_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    # ── Dataset summary ────────────────────────────────────────────────────
    print(f"\n{'DATASET':}")
    print(SEP2)
    total = len(df)
    real  = (df["label"] == "REAL").sum()
    fake  = (df["label"] == "FAKE").sum()
    print(f"  Total articles : {total}")
    print(f"  REAL           : {real}  ({real/total*100:.1f}%)")
    print(f"  FAKE           : {fake}  ({fake/total*100:.1f}%)")
    print(f"  Test set size  : {len(y_test)}")
    print(f"  Train set size : {total - len(y_test)}")

    # ── Feature summary ────────────────────────────────────────────────────
    print(f"\n{'LINGUISTIC FEATURES (mean by class)':}")
    print(SEP2)
    feat_cols = ["word_count", "excl_count", "caps_ratio",
                 "urgency_score", "nlp_credibility_score", "avg_word_len"]
    grp = df[feat_cols + ["label"]].groupby("label").mean().round(3)
    print(grp.to_string())

    # ── All model results from JSON ────────────────────────────────────────
    print(f"\n{'ALL MODELS (from saved results)':}")
    print(SEP2)
    header = f"  {'Model':<22} {'Acc':>7} {'AUC':>7} {'F1':>7} {'CV':>7} {'Time':>7}"
    print(header)
    print("  " + "-"*58)
    for name, r in summary.items():
        if name == "best_model":
            continue
        star = " ★" if name == best_name else "  "
        print(f"{star} {name:<22} "
              f"{r['accuracy']:>7.4f} "
              f"{r['auc']:>7.4f} "
              f"{r.get('f1', 0):>7.4f} "
              f"{r['cv_mean']:>7.4f} "
              f"{r.get('train_time', 0):>6.2f}s")

    # ── Best model detail ──────────────────────────────────────────────────
    print(f"\n{'BEST MODEL: ' + best_name:}")
    print(SEP2)
    metrics = [
        ("Accuracy",           acc,  True),
        ("AUC-ROC",            auc,  True),
        ("Precision",          prec, True),
        ("Recall",             rec,  True),
        ("F1-Score",           f1,   True),
        ("Balanced Accuracy",  bal,  True),
        ("Matthews Corr. (MCC)", (mcc+1)/2, False),  # normalised for bar
    ]
    for label, val, show_bar in metrics:
        bar = f"[{_bar(val)}]" if show_bar else ""
        raw = mcc if label.startswith("Matthews") else val
        print(f"  {label:<24} {raw:>7.4f}  {bar}")

    # ── Confusion matrix ───────────────────────────────────────────────────
    print(f"\n{'CONFUSION MATRIX':}")
    print(SEP2)
    tn, fp, fn, tp = cm.ravel()
    print(f"                   Predicted REAL   Predicted FAKE")
    print(f"  Actual REAL      {tn:>10}       {fp:>10}")
    print(f"  Actual FAKE      {fn:>10}       {tp:>10}")
    print()
    print(f"  True Positives  (FAKE correctly caught) : {tp}")
    print(f"  True Negatives  (REAL correctly passed) : {tn}")
    print(f"  False Positives (REAL flagged as FAKE)  : {fp}  ← Type I error")
    print(f"  False Negatives (FAKE missed as REAL)   : {fn}  ← Type II error")

    # ── Classification report ──────────────────────────────────────────────
    print(f"\n{'CLASSIFICATION REPORT':}")
    print(SEP2)
    print(classification_report(
        y_test, y_pred,
        target_names=["REAL", "FAKE"],
        digits=4
    ))

    # ── Top TF-IDF tokens ─────────────────────────────────────────────────
    try:
        tfidf  = model.named_steps["tfidf"]
        clf    = model.named_steps["clf"]
        vocab  = np.array(tfidf.get_feature_names_out())
        if hasattr(clf, "coef_"):
            coefs = clf.coef_[0]
            top_fake = vocab[np.argsort(coefs)[-15:][::-1]]
            top_real = vocab[np.argsort(coefs)[:15]]
            print(f"{'TOP TF-IDF TOKENS':}")
            print(SEP2)
            print(f"  Most FAKE-leaning  : {', '.join(top_fake)}")
            print(f"  Most REAL-leaning  : {', '.join(top_real)}")
    except Exception:
        pass

    print(f"\n{SEP}\n")


if __name__ == "__main__":
    run()
