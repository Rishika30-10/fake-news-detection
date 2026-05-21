"""
src/predict.py
Classify one article or a batch CSV using the saved best model.

Usage:
  python src/predict.py                              # interactive prompt
  python src/predict.py --text "Your headline here" # single article
  python src/predict.py --batch input.csv           # batch CSV (needs 'text' column)
  python src/predict.py --batch input.csv --out results.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, pickle
import pandas as pd
from src.preprocessor import clean, extract_hand_features
from config.config import MODEL_SAVE_PATH


# ── Load model ────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"No model at {MODEL_SAVE_PATH}. Run  python run.py  first."
        )
    with open(MODEL_SAVE_PATH, "rb") as f:
        return pickle.load(f)


# ── Single prediction ─────────────────────────────────────────────────────
def predict(text: str, model=None) -> dict:
    if model is None:
        model = load_model()
    cleaned = clean(text)
    label   = model.predict([cleaned])[0]
    prob    = model.predict_proba([cleaned])[0]
    feats   = extract_hand_features(text)
    return {
        "label":            "FAKE" if label == 1 else "REAL",
        "confidence":       round(float(max(prob)), 4),
        "prob_real":        round(float(prob[0]), 4),
        "prob_fake":        round(float(prob[1]), 4),
        "word_count":       feats["word_count"],
        "excl_count":       feats["excl_count"],
        "caps_ratio":       feats["caps_ratio"],
        "urgency_score":       feats["urgency_score"],
        "nlp_credibility_score": feats["nlp_credibility_score"],
    }


# ── Batch prediction ──────────────────────────────────────────────────────
def predict_batch(csv_path: str, out_path: str = None, model=None) -> pd.DataFrame:
    if model is None:
        model = load_model()
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        raise ValueError("CSV must contain a 'text' column.")

    print(f"[predict] Processing {len(df)} articles …")
    cleaned   = df["text"].apply(clean)
    labels    = model.predict(cleaned)
    probs     = model.predict_proba(cleaned)

    df["predicted_label"] = ["FAKE" if l == 1 else "REAL" for l in labels]
    df["prob_real"]       = probs[:, 0].round(4)
    df["prob_fake"]       = probs[:, 1].round(4)
    df["confidence"]      = df[["prob_real","prob_fake"]].max(axis=1)

    out = out_path or csv_path.replace(".csv", "_predictions.csv")
    df.to_csv(out, index=False)
    print(f"[predict] Results saved → {out}")
    print(df[["predicted_label","confidence"]].value_counts("predicted_label").to_string())
    return df


# ── Pretty console output ─────────────────────────────────────────────────
def _print_result(result: dict, text: str = ""):
    bar_len = int(result["confidence"] * 32)
    bar     = "█" * bar_len + "░" * (32 - bar_len)
    symbol  = "⚠   FAKE NEWS" if result["label"] == "FAKE" else "✓   REAL NEWS"
    sep     = "─" * 54

    print(f"\n{sep}")
    if text:
        print(f"  Text   : {text[:70]}{'…' if len(text)>70 else ''}")
        print(sep)
    print(f"  Result : {symbol}")
    print(f"  Conf.  : [{bar}] {result['confidence']*100:.1f}%")
    print(f"  P(REAL): {result['prob_real']:.4f}   P(FAKE): {result['prob_fake']:.4f}")
    print(sep)
    print(f"  Linguistic signals:")
    print(f"    Word count       : {result['word_count']}")
    print(f"    Exclamation marks: {result['excl_count']}")
    print(f"    CAPS ratio       : {result['caps_ratio']:.3f}")
    print(f"    Urgency phrases  : {result['urgency_score']}")
    print(f"    Credibility cues : {result['nlp_credibility_score']}")
    print(f"{sep}\n")


# ── CLI ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Fake News Classifier")
    parser.add_argument("--text",  type=str, help="Single article text")
    parser.add_argument("--batch", type=str, help="Path to CSV with 'text' column")
    parser.add_argument("--out",   type=str, help="Output CSV path for batch mode")
    args = parser.parse_args()

    model = load_model()
    print(f"[predict] Model loaded  ✓")

    if args.batch:
        predict_batch(args.batch, args.out, model)

    elif args.text:
        result = predict(args.text, model)
        _print_result(result, args.text)

    else:
        print("[predict] Interactive mode — type 'quit' to exit.\n")
        while True:
            text = input("Enter article text: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                print("Bye!")
                break
            if text:
                result = predict(text, model)
                _print_result(result, text)


if __name__ == "__main__":
    main()
