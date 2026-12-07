import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from src.scraper import scrape_google_play
from src.preprocessing import preprocess_dataframe, clean_dataset, clean_text
from src.representation import build_tfidf, train_word2vec, train_fasttext, load_glove, document_vectors
from src.language_model import train_ngram_model, predict_next_words, generate_text
from src.classification import train_classifier, predict_review
from src.analytics import word_frequency, make_wordcloud_image, topic_model

st.set_page_config(page_title="Text Mining & NLP ", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#101827,#172b45); color: white; margin-bottom: 1rem;}
.hero h1 {font-size: 2.15rem; margin-bottom: .3rem;}
.hero p {color: #cbd5e1; margin-bottom: 0;}
div[data-testid="stMetric"] {background: rgba(100,116,139,.08); padding: 12px; border-radius: 12px;}
</style>
<div class="hero">
<h1> Text Mining & NLP </h1>
<p>From customer-review collection to preprocessing, embeddings, language models and text classification.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Project workspace")
module = st.sidebar.radio("Navigate", [
    "1 · Text Mining & Data Collection",
    "2 · Text Preprocessing",
    "3 · Text Representation",
    "4 · Language Model",
    "5 · Classification",
    "6 · Insights & Topic Modeling"
])


if "data" not in st.session_state:
    st.session_state.data = None
if "processed" not in st.session_state:
    st.session_state.processed = None
if "cleaned_data" not in st.session_state:
    st.session_state.cleaned_data = None
if "cleaning_report" not in st.session_state:
    st.session_state.cleaning_report = None
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None
if "classifier" not in st.session_state:
    st.session_state.classifier = None
if "lm" not in st.session_state:
    st.session_state.lm = None

def active_df():
    return st.session_state.processed if st.session_state.processed is not None else st.session_state.data

def show_dataset(df):
    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", len(df.columns))
        c3.metric("Missing cells", int(df.isna().sum().sum()))
        st.dataframe(df.head(100), use_container_width=True)

if module == "1 · Text Mining & Data Collection":
    st.header("1. Text Mining & Data Collection")
    st.write("Collect customer reviews from a public Google Play app listing, or upload an existing CSV.")
    st.info("Google Play scraping depends on availability and rate limits. The app reports the actual number collected; it does not promise a fixed count.")
    tab1, tab2 = st.tabs(["Scrape Google Play", "Upload CSV"])
    with tab1:
        url = st.text_input("Google Play URL", "https://play.google.com/store/apps/details?id=com.spotify.music")
        target = st.number_input("Maximum reviews to request", min_value=100, max_value=10000, value=2500, step=100)
        country = st.selectbox("Country", ["in", "us", "gb", "ca", "au"], index=0)
        language = st.selectbox("Language", ["en", "hi", "es", "fr", "de"], index=0)
        if st.button("Start scraping", type="primary"):
            with st.spinner("Collecting reviews. Please wait..."):
                try:
                    df = scrape_google_play(url, int(target), country, language)
                    st.session_state.data = df
                    st.session_state.processed = None
                    st.session_state.cleaned_data = None
                    st.session_state.cleaning_report = None
                    st.success(f"Collected {len(df):,} unique reviews.")
                except Exception as e:
                    st.error(str(e))
        
    with tab2:
        uploaded = st.file_uploader("Upload CSV containing a review/text column", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.session_state.data = df
            st.session_state.processed = None
            st.session_state.cleaned_data = None
            st.session_state.cleaning_report = None
            st.success(f"Loaded {len(df):,} rows.")
    show_dataset(st.session_state.data)
    if st.session_state.data is not None:
        st.download_button("Download raw dataset", st.session_state.data.to_csv(index=False).encode("utf-8"), "raw_reviews.csv", "text/csv")

elif module == "2 · Text Preprocessing":
    st.header("2. Text Preprocessing")
    st.write("Clean the review dataset before using it in the NLP modules.")
    df = st.session_state.data
    if df is None:
        st.warning("First scrape reviews or upload a CSV in Text Mining & Data Collection.")
    else:
        text_col = st.selectbox(
            "Choose the review/text column", df.columns,
            index=list(df.columns).index("review") if "review" in df.columns else 0
        )
        st.subheader("Dataset cleaning")
        st.caption("Cleaning is performed first. The original collected/uploaded dataset is kept unchanged.")
        remove_duplicates = st.checkbox("Remove duplicate reviews (case and whitespace insensitive)", True)
        drop_any_missing = st.checkbox(
            "Remove rows containing a missing value in any column", False,
            help="Off by default because optional metadata (for example, developer replies) may be missing. Missing review text is always removed."
        )
        if st.button("Clean dataset", type="primary"):
            try:
                cleaned_df, cleaning_report = clean_dataset(
                    df, text_col,
                    drop_any_missing=drop_any_missing,
                    remove_duplicates=remove_duplicates
                )
                # Produce the cleaned text field used by the downstream NLP modules.
                cleaned_df["cleaned_text"] = cleaned_df[text_col].apply(
                    lambda value: clean_text(value)
                )
                st.session_state.cleaned_data = cleaned_df
                st.session_state.cleaning_report = cleaning_report
                st.session_state.processed = cleaned_df.copy()
                st.success("Dataset cleaning completed.")
            except Exception as e:
                st.error(str(e))

        if st.session_state.get("cleaning_report") is not None:
            report = st.session_state.cleaning_report
            st.subheader("Cleaning report")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows before", f"{report['rows_before']:,}")
            c2.metric("Rows after", f"{report['rows_after']:,}")
            c3.metric("Rows removed", f"{report['rows_before'] - report['rows_after']:,}")
            c4.metric("Missing cells remaining", f"{report['missing_cells_after']:,}")
            with st.expander("Detailed cleaning breakdown", expanded=True):
                st.write({
                    "Completely empty rows removed": report["empty_rows_removed"],
                    "Rows with missing/blank review text removed": report["missing_or_blank_review_rows_removed"],
                    "Rows removed for other missing values": report["rows_removed_for_other_missing_values"],
                    "Duplicate reviews removed": report["duplicate_reviews_removed"],
                    "Missing cells before": report["missing_cells_before"],
                    "Missing cells after": report["missing_cells_after"],
                })
            cleaned_out = st.session_state.cleaned_data
            st.subheader("Cleaned dataset preview")
            show_dataset(cleaned_out)
            st.download_button(
                "Download cleaned dataset",
                cleaned_out.to_csv(index=False).encode("utf-8"),
                "cleaned_reviews.csv",
                "text/csv"
            )
            st.info("The cleaned dataset is now used by Text Representation, Language Model, Classification, and Insights. No tokenization, stemming, lemmatization, or POS tagging is run on this page.")

elif module == "3 · Text Representation":
    st.header("3. Text Representation")
    df = active_df()
    if df is None:
        st.warning("Load and preprocess reviews first.")
    else:
        text_col = "lemmatized_text" if "lemmatized_text" in df.columns else ("cleaned_text" if "cleaned_text" in df.columns else "review")
        docs = df[text_col].fillna("").astype(str).tolist()
        method = st.selectbox("Representation method", ["Bag of Words", "TF-IDF", "Word2Vec (CBOW / Skip-Gram)", "FastText", "GloVe"])
        if method in ["Bag of Words", "TF-IDF"]:
            max_features = st.slider("Maximum vocabulary size", 500, 10000, 3000, 500)
            if st.button("Build sparse document-term matrix"):
                try:
                    vec, matrix, terms = build_tfidf(docs, max_features, method == "Bag of Words")
                    st.session_state.vectorizer = vec
                    st.session_state.matrix = matrix
                    st.session_state.terms = terms
                    st.success(f"Matrix created: {matrix.shape[0]} documents × {matrix.shape[1]} terms.")
                except Exception as e: st.error(str(e))
            if "matrix" in st.session_state:
                mat = st.session_state.matrix
                st.write(f"Matrix shape: **{mat.shape}**")
                st.dataframe(pd.DataFrame(mat[:10,:30].toarray(), columns=st.session_state.terms[:30]), use_container_width=True)
                st.download_button("Download vocabulary", pd.DataFrame({"term": st.session_state.terms}).to_csv(index=False).encode(), "vocabulary.csv")
        elif method in ["Word2Vec (CBOW / Skip-Gram)", "FastText"]:
            dim = st.select_slider("Embedding dimension", options=[50, 100, 200, 300], value=100)
            window = st.slider("Context window", 2, 10, 5)
            sg = st.radio("Training objective", ["CBOW", "Skip-Gram"], horizontal=True) == "Skip-Gram"
            if st.button("Train embedding model"):
                try:
                    model = train_word2vec(docs, dim, window, sg) if method.startswith("Word2Vec") else train_fasttext(docs, dim, window, sg)
                    st.session_state.embedding_model = model
                    st.session_state.embedding_kind = method
                    st.success("Embedding model trained on the review corpus.")
                except Exception as e: st.error(str(e))
            model = st.session_state.embedding_model
            if model is not None:
                word = st.text_input("Find words similar to", "music")
                if st.button("Find similar words"):
                    try: st.dataframe(pd.DataFrame(model.wv.most_similar(word, topn=10), columns=["word","similarity"]))
                    except Exception as e: st.warning(str(e))
                st.caption("Word2Vec and FastText are trained from your collected reviews. They are not contextual transformer models.")
        else:
            st.write("GloVe uses pretrained global word co-occurrence vectors.")
            glove_path = st.text_input("Local GloVe file path (optional)", "models/glove.6B.100d.txt")
            st.warning("Download a GloVe file separately and place it at the path above. The app does not silently download a large model.")
            if st.button("Load GloVe vectors"):
                try:
                    glove = load_glove(glove_path)
                    st.session_state.glove = glove
                    st.success(f"Loaded {len(glove):,} GloVe word vectors.")
                except Exception as e: st.error(str(e))
            if "glove" in st.session_state:
                word = st.text_input("Inspect GloVe word", "music")
                if word in st.session_state.glove:
                    st.write(st.session_state.glove[word][:20])
                else: st.caption("Word not found in loaded vocabulary.")

elif module == "4 · Language Model":
    st.header("4. Language Model")
    df = active_df()
    if df is None:
        st.warning("Load reviews first.")
    else:
        text_col = "cleaned_text" if "cleaned_text" in df.columns else "review"
        corpus = df[text_col].fillna("").astype(str).tolist()
        st.write("This module implements a statistical n-gram language model (unigram, bigram or trigram), following the course material.")
        n = st.radio("N-gram order", [1,2,3], index=2, horizontal=True)
        if st.button("Train n-gram model", type="primary"):
            st.session_state.lm = train_ngram_model(corpus, n)
            st.success("Language model trained.")
        if st.session_state.lm:
            prefix = st.text_input("Enter a starting phrase", "spotify music")
            if st.button("Predict next words"):
                preds = predict_next_words(st.session_state.lm, prefix, 10)
                st.dataframe(pd.DataFrame(preds, columns=["next_word","probability"]))
            if st.button("Generate a short continuation"):
                st.write(generate_text(st.session_state.lm, prefix, 20))

elif module == "5 · Classification":
    st.header("5. Text Classification")
    df = active_df()
    if df is None:
        st.warning("Load reviews first.")
    else:
        text_col = "lemmatized_text" if "lemmatized_text" in df.columns else ("cleaned_text" if "cleaned_text" in df.columns else "review")
        if "sentiment" not in df.columns:
            if "rating" in df.columns:
                df = df.copy()
                df["sentiment"] = pd.to_numeric(df["rating"], errors="coerce").apply(lambda x: "Positive" if x >= 4 else ("Neutral" if x == 3 else "Negative") if pd.notna(x) else np.nan)
            else:
                st.warning("No sentiment label found. Upload a labeled dataset or include a rating column.")
        if "sentiment" in df.columns:
            labeled = df.dropna(subset=[text_col, "sentiment"]).copy()
            
            algo = st.selectbox("Classifier", ["Multinomial Naive Bayes", "Logistic Regression", "Linear SVM"])
            test_size = st.slider("Test set percentage", 10, 40, 20, 5)
            if st.button("Train and evaluate classifier", type="primary"):
                try:
                    model, metrics, report, cm, labels = train_classifier(labeled[text_col], labeled["sentiment"], algo, test_size/100)
                    st.session_state.classifier = model
                    st.session_state.classifier_text_col = text_col
                    st.success("Model trained.")
                    c1,c2,c3 = st.columns(3)
                    c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
                    c2.metric("Precision (macro)", f"{metrics['precision']:.3f}")
                    c3.metric("F1 (macro)", f"{metrics['f1']:.3f}")
                    st.text(report)
                    fig = px.imshow(cm, text_auto=True, x=labels, y=labels, labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion matrix")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e: st.error(str(e))
            if st.session_state.classifier:
                new_review = st.text_area("Try a new review", "The app keeps crashing and the ads are annoying.")
                if st.button("Classify review"):
                    st.write(predict_review(st.session_state.classifier, new_review))

elif module == "6 · Insights & Topic Modeling":
    st.header("6. Insights & Topic Modeling")
    df = active_df()
    if df is None:
        st.warning("Load reviews first.")
    else:
        text_col = "lemmatized_text" if "lemmatized_text" in df.columns else ("cleaned_text" if "cleaned_text" in df.columns else "review")
        docs = df[text_col].fillna("").astype(str).tolist()
        freq = word_frequency(docs, 25)
        if len(freq):
            st.subheader("Most frequent terms")
            st.plotly_chart(px.bar(freq, x="word", y="count", title="Top 25 terms"), use_container_width=True)
        st.subheader("Topic modeling with LDA")
        topics = st.slider("Number of topics", 2, 12, 5)
        if st.button("Run LDA topic modeling"):
            try:
                result = topic_model(docs, topics)
                for i, terms in enumerate(result, 1):
                    st.write(f"**Topic {i}:** " + ", ".join(terms))
            except Exception as e: st.error(str(e))
        if st.button("Generate word cloud"):
            try:
                st.image(make_wordcloud_image(docs), use_container_width=True)
            except Exception as e: st.error(str(e))

st.sidebar.divider()

