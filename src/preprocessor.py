"""
src/preprocessor.py
NLP text cleaning and normalisation pipeline.

Can be used standalone or imported by other modules.
"""
import re
import string


# ── Patterns compiled once at import time ─────────────────────────────────
_URL_RE    = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE   = re.compile(r"<.*?>")
_MENTION   = re.compile(r"@\w+")
_HASHTAG   = re.compile(r"#\w+")
_NUMBERS   = re.compile(r"\b\d+\b")
_MULTI_SP  = re.compile(r"\s+")
_PUNCT     = str.maketrans("", "", string.punctuation)


def clean(text: str, *, lowercase: bool = True) -> str:
    """
    Full cleaning pipeline for a single text string.

    Steps:
      1. Strip HTML tags
      2. Remove URLs
      3. Remove @mentions and #hashtags
      4. Remove standalone numbers
      5. Strip punctuation
      6. Collapse whitespace
      7. Optionally lowercase
    """
    if not isinstance(text, str):
        return ""
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(" ", text)
    text = _NUMBERS.sub(" ", text)
    text = text.translate(_PUNCT)
    text = _MULTI_SP.sub(" ", text).strip()
    if lowercase:
        text = text.lower()
    return text


def extract_hand_features(text: str) -> dict:
    """
    Return a dict of interpretable linguistic features for one article.
    These supplement TF-IDF in analysis and reporting.
    """
    raw   = text                          # preserve case for caps analysis
    lower = text.lower()

    words      = raw.split()
    n_words    = max(len(words), 1)
    n_chars    = max(len(raw), 1)

    caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)
    caps_ratio = sum(1 for c in raw if c.isupper()) / n_chars

    return {
        "word_count":      n_words,
        "char_count":      n_chars,
        "excl_count":      raw.count("!"),
        "question_count":  raw.count("?"),
        "caps_words":      caps_words,
        "caps_ratio":      round(caps_ratio, 4),
        "avg_word_len":    round(sum(len(w) for w in words) / n_words, 2),
        "has_url":         int(bool(_URL_RE.search(raw))),
        "quote_count":     raw.count('"'),
        # Fake-news red-flag phrases
        "urgency_score":   sum(1 for p in [
            "share before", "before it's deleted", "they don't want",
            "mainstream media", "wake up", "do your own research",
            "big pharma", "they are hiding", "banned", "censored",
            "breaking", "shocking", "exposed", "you won't believe",
        ] if p in lower),
        # Real-news credibility signals (renamed to avoid clash with dataset column)
        "nlp_credibility_score": sum(1 for p in [
            "according to", "peer-reviewed", "officials confirmed",
            "published study", "independent", "researchers",
            "university", "analysts", "data show", "evidence suggests",
            "said in a statement", "verified", "government",
        ] if p in lower),
    }


if __name__ == "__main__":
    samples = [
        "SHOCKING!! Scientists SILENCED after Big Pharma covers up CURE — share before deleted!",
        "According to peer-reviewed research, moderate exercise reduces cardiovascular risk.",
    ]
    for s in samples:
        print(f"\nText : {s[:60]}…")
        print(f"Clean: {clean(s)}")
        feats = extract_hand_features(s)
        for k, v in feats.items():
            print(f"  {k:22s}: {v}")
