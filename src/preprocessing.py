import re, html
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

def ensure_nltk():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger")
    ]
    for path, package in resources:
        try: nltk.data.find(path)
        except LookupError: nltk.download(package, quiet=True)

def clean_text(text, lower=True, remove_html=True, remove_urls=True, remove_punct=True, expand=True):
    text = "" if pd.isna(text) else str(text)
    if remove_html:
        text = html.unescape(text)
        text = re.sub(r"<[^>]+>", " ", text)
    if expand:
        try:
            import contractions
            text = contractions.fix(text)
        except ImportError:
            text = re.sub(r"\bdon't\b", "do not", text, flags=re.I)
            text = re.sub(r"\bcan't\b", "cannot", text, flags=re.I)
    if remove_urls:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    if lower:
        text = text.lower()
    if remove_punct:
        # Preserve apostrophe expansion already applied; retain letters and whitespace.
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_dataset(df, text_col, drop_any_missing=False, remove_duplicates=True):
    """Dataset-level cleaning. Returns a cleaned copy and an audit report."""
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' was not found.")
    out = df.copy()
    before_rows = len(out)
    missing_before = int(out.isna().sum().sum())

    # Convert blank/whitespace-only string cells into proper missing values.
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(
            lambda value: pd.NA if isinstance(value, str) and not value.strip() else value
        )

    all_empty_before = len(out)
    out = out.dropna(how="all")
    empty_rows_removed = all_empty_before - len(out)

    # Reviews without text cannot be used by downstream NLP modules.
    no_text_before = len(out)
    out = out.dropna(subset=[text_col]).copy()
    out[text_col] = out[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    out = out[out[text_col].ne("")]
    missing_review_rows_removed = no_text_before - len(out)

    missing_value_rows_removed = 0
    if drop_any_missing:
        any_missing_before = len(out)
        out = out.dropna()
        missing_value_rows_removed = any_missing_before - len(out)

    duplicate_rows_removed = 0
    if remove_duplicates and len(out):
        normalized = out[text_col].astype(str).str.casefold().str.replace(
            r"\s+", " ", regex=True
        ).str.strip()
        duplicate_mask = normalized.duplicated(keep="first")
        duplicate_rows_removed = int(duplicate_mask.sum())
        out = out.loc[~duplicate_mask].copy()

    report = {
        "rows_before": before_rows,
        "rows_after": len(out),
        "empty_rows_removed": empty_rows_removed,
        "missing_or_blank_review_rows_removed": missing_review_rows_removed,
        "rows_removed_for_other_missing_values": missing_value_rows_removed,
        "duplicate_reviews_removed": duplicate_rows_removed,
        "missing_cells_before": missing_before,
        "missing_cells_after": int(out.isna().sum().sum()),
    }
    return out.reset_index(drop=True), report


def preprocess_dataframe(df, text_col, lower=True, remove_html=True, remove_urls=True,
                         remove_punct=True, expand=True, remove_stop=True,
                         stemming=True, lemmatize=True, tokenize=True):
    ensure_nltk()
    out = df.copy()
    out["cleaned_text"] = out[text_col].apply(lambda x: clean_text(x, lower, remove_html, remove_urls, remove_punct, expand))
    stop_set = set(stopwords.words("english")) if remove_stop else set()
    # Keep negation terms: removing "not" can reverse review sentiment.
    stop_set -= {"not", "no", "nor"}
    stemmer, lemma = PorterStemmer(), WordNetLemmatizer()

    def tokens_for(s):
        try: return word_tokenize(s)
        except LookupError: return re.findall(r"\b\w+\b", s)

    out["tokens"] = out["cleaned_text"].apply(tokens_for) if tokenize else out["cleaned_text"]
    out["without_stopwords"] = out["tokens"].apply(lambda ts: [t for t in ts if t.lower() not in stop_set]) if tokenize else out["tokens"]
    if stemming:
        out["stemmed_text"] = out["without_stopwords"].apply(lambda ts: " ".join(stemmer.stem(t) for t in ts))
    if lemmatize:
        out["lemmatized_text"] = out["without_stopwords"].apply(lambda ts: " ".join(lemma.lemmatize(t) for t in ts))
    if tokenize:
        out["tokens"] = out["tokens"].apply(lambda x: " ".join(x))
        out["without_stopwords"] = out["without_stopwords"].apply(lambda x: " ".join(x))
        # Sentence tokenization is useful to inspect sentence boundaries.
        out["sentences"] = out["cleaned_text"].apply(lambda s: sent_tokenize(s) if s else [])
        out["sentences"] = out["sentences"].apply(lambda x: " || ".join(x))

        # POS tagging: assign grammatical labels such as NN, VB, JJ.
        try:
            token_lists = out["cleaned_text"].apply(tokens_for)
            out["pos_tags"] = token_lists.apply(
                lambda ts: " ".join(f"{word}/{tag}" for word, tag in nltk.pos_tag(ts))
            )
        except LookupError:
            out["pos_tags"] = "POS tagger resource unavailable; download NLTK tagger data."

        # Integer encoding: build a corpus vocabulary ordered by frequency.
        from collections import Counter
        token_lists = out["without_stopwords"].apply(lambda x: x.split())
        vocab_counts = Counter(token for row in token_lists for token in row)
        word_to_id = {word: idx + 1 for idx, (word, _) in enumerate(vocab_counts.most_common())}
        out["integer_encoded"] = token_lists.apply(
            lambda ts: " ".join(str(word_to_id[token]) for token in ts)
        )

        # Padding: pad/truncate each sequence to a common length of 100.
        max_len = 100
        def pad_sequence(ts):
            ids = [word_to_id[token] for token in ts][:max_len]
            return ids + [0] * (max_len - len(ids))
        out["padded_sequence"] = token_lists.apply(pad_sequence).apply(
            lambda ids: " ".join(map(str, ids))
        )
    return out
