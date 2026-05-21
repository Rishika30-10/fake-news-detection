"""
src/feature_engineering.py
Adds hand-crafted linguistic features to the dataset DataFrame.
These sit alongside TF-IDF and make EDA much richer.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.preprocessor import clean, extract_hand_features


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add columns to df in-place (returns a copy):
      - combined        : cleaned title + text
      - word_count, char_count, excl_count, question_count
      - caps_words, caps_ratio, avg_word_len
      - has_url, quote_count
      - urgency_score, credibility_score (phrase-based)
      - label_num       : 0 = REAL, 1 = FAKE
    """
    df = df.copy()

    # Combined raw text (for TF-IDF)
    df["combined_raw"]   = df["title"] + " " + df["text"]

    # Cleaned text (for display / further NLP)
    df["combined_clean"] = df["combined_raw"].apply(clean)

    # Hand features
    feats = df["combined_raw"].apply(extract_hand_features)
    feat_df = pd.DataFrame(feats.tolist(), index=df.index)
    df = pd.concat([df, feat_df], axis=1)

    # Numeric label
    df["label_num"] = (df["label"] == "FAKE").astype(int)

    return df


if __name__ == "__main__":
    from config.config import RAW_DATA_PATH
    df = pd.read_csv(RAW_DATA_PATH, index_col="id")
    enriched = enrich(df)
    print(enriched[["label", "word_count", "excl_count",
                     "caps_ratio", "urgency_score",
                     "nlp_credibility_score"]].groupby(
        enriched["label"]).mean().round(3).to_string())
