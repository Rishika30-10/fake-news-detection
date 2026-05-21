"""
run.py  ─  Single entry-point for the entire pipeline.

Steps executed in order:
  1. Generate dataset          →  data/fake_news_dataset.csv
  2. Enrich with NLP features  →  (in-memory)
  3. Train 4 models            →  models/best_model.pkl
  4. Evaluate & report         →  reports/evaluation_report.txt
  5. Save results JSON         →  reports/model_results.json
  6. Display 11 interactive plots in console windows

Usage:
  python run.py                   # full pipeline (recommended)
  python run.py --skip-data       # reuse existing CSV, re-train everything
  python run.py --skip-train      # skip training, show plots from saved results
"""
import argparse, sys, os

def _banner(msg):
    w = 58
    print("\n╔" + "═"*w + "╗")
    print(f"║  {msg:<{w-2}}║")
    print("╚" + "═"*w + "╝\n")


def main():
    parser = argparse.ArgumentParser(
        description="Fake News Detection — full ML pipeline"
    )
    parser.add_argument("--skip-data",  action="store_true",
                        help="Skip dataset generation, reuse existing CSV")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, display plots from saved model")
    args = parser.parse_args()

    _banner("FAKE NEWS DETECTION — FULL PIPELINE")

    # ── Step 1: Dataset ────────────────────────────────────────────────────
    if not args.skip_data and not args.skip_train:
        print("─── Step 1/4  Generate dataset ───")
        from src.data_generator import generate
        generate()
    else:
        print("[run] Skipping data generation — using existing CSV.\n")

    # ── Step 2-4: Train, evaluate, plot ───────────────────────────────────
    if not args.skip_train:
        print("─── Step 2/4  Train & evaluate models ───")
        from src.train import run as train_run
        train_run()
    else:
        # ── Plot only from saved artefacts ─────────────────────────────────
        print("─── Plotting from saved artefacts ───\n")
        import json, pickle
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import confusion_matrix, roc_auc_score

        from config.config import (
            RAW_DATA_PATH, RESULTS_JSON, MODEL_SAVE_PATH,
            TEST_SIZE, RANDOM_SEED,
        )
        from src.feature_engineering import enrich
        from src.visualizer import generate_all

        df    = pd.read_csv(RAW_DATA_PATH, index_col="id")
        df    = enrich(df)
        y     = df["label_num"]
        X     = df["combined_clean"]

        with open(RESULTS_JSON) as f:
            summary = json.load(f)
        with open(MODEL_SAVE_PATH, "rb") as f:
            model = pickle.load(f)

        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        best   = summary.get("best_model", list(summary)[0])

        results_mini = {
            n: dict(
                accuracy  = summary[n]["accuracy"],
                auc       = summary[n]["auc"],
                precision = summary[n].get("precision", 0),
                recall    = summary[n].get("recall", 0),
                f1        = summary[n].get("f1", 0),
                cv_mean   = summary[n]["cv_mean"],
                cv_std    = summary[n]["cv_std"],
                train_time= summary[n].get("train_time", 0),
                report    = summary[n]["report"],
                y_pred    = y_pred.tolist(),
                y_prob    = y_prob.tolist(),
                confusion  = confusion_matrix(y_test, y_pred),
            )
            for n in summary if n != "best_model"
        }
        generate_all(df, results_mini, y_test, best)

    _banner("✓  Pipeline complete!")
    print("  Outputs:")
    print("    data/fake_news_dataset.csv")
    print("    models/best_model.pkl")
    print("    reports/model_results.json")
    print("    reports/evaluation_report.txt")
    print()
    print("  To classify a new article:")
    print('    python src/predict.py --text "Your headline here"')
    print()
    print("  To classify a batch CSV:")
    print("    python src/predict.py --batch articles.csv")
    print()


if __name__ == "__main__":
    main()
