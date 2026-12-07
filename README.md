# Text Mining & NLP Studio

A complete Streamlit web application built around the five stages from the whiteboard:

1. Text Mining & Data Collection
2. Text Preprocessing
3. Text Representation
4. Language Model
5. Classification

An additional Insights page provides word-frequency analysis, word clouds and LDA topic modeling.

## Models and methods included

- Scraping: Google Play reviews through `google-play-scraper`
- Preprocessing: HTML cleanup, URL removal, lowercasing, contraction expansion, regex cleanup, sentence/word tokenization, stopword removal, stemming, lemmatization, POS tagging, integer encoding and padding
- Representation: Bag of Words, TF-IDF, Word2Vec (CBOW and Skip-Gram), FastText and GloVe
- Language model: statistical unigram, bigram and trigram models with add-one smoothing and next-word prediction
- Classification: Multinomial Naive Bayes, Logistic Regression and Linear SVM
- Extra: word frequency, word cloud and LDA topic modeling

**No BERT, transformer embeddings, or hosted LLM APIs are used.**

## Run locally (Windows)

```bash
# 1. Extract the ZIP and open a terminal in the project folder
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Launch the website
streamlit run app.py
```

The browser should open at `http://localhost:8501`.

## First run

1. Open **1 · Text Mining & Data Collection**.
2. Use the Spotify Google Play URL:
   `https://play.google.com/store/apps/details?id=com.spotify.music`
3. Request up to 2,500 reviews. The actual number depends on Google Play availability, pagination, country/language and rate limits.
4. Go to **2 · Text Preprocessing** and select the `review` column.
5. Run preprocessing and download the processed CSV.
6. Explore BOW/TF-IDF, train Word2Vec or FastText, or load GloVe.
7. Train a statistical n-gram model.
8. Train and evaluate a classifier.

## GloVe setup

GloVe is a pretrained embedding model. It is not downloaded automatically by this app.

1. Download a GloVe text vector file from the official Stanford GloVe project page:
   https://nlp.stanford.edu/projects/glove/
2. For example, use `glove.6B.100d.txt`.
3. Place it at `models/glove.6B.100d.txt` (create the `models` folder).
4. In the Text Representation page, choose GloVe and load that path.

GloVe files can be large. You may alternatively train Word2Vec or FastText directly on your own review corpus without a pretrained file.

## Important notes

- Google Play scraping is unofficial and may be affected by endpoint changes, availability or rate limits. This project cannot guarantee 2,500 results.
- Follow the website's terms and applicable law. Collect only the data you need and do not republish reviewer identifiers unnecessarily.
- Rating-derived sentiment labels are weak labels: 4–5 stars = Positive, 3 = Neutral, 1–2 = Negative. A rating is not always the same as the sentiment expressed in the text.
- Keep negation words such as `not`, `no` and `nor` during stopword removal because deleting them can reverse meaning.
- Do not compare model scores without checking class balance, duplicate reviews, train/test leakage and label quality.
- GloVe, Word2Vec and FastText produce static word vectors. They are not contextual embeddings like BERT.
- The n-gram model is a statistical language model; it demonstrates next-word probabilities, not modern generative LLM capability.

## Suggested academic workflow

- Save raw data before preprocessing.
- Keep raw text and each transformed text column for comparison.
- Use a fixed random seed for classification.
- Report accuracy, macro precision, macro recall, macro F1 and a confusion matrix.
- Use a stratified train/test split.
- Document the number of reviews actually collected and the scrape date.


## Dataset cleaning update
The original website modules and navigation are retained. In **2 · Text Preprocessing**, the page now performs dataset-level cleaning only:
- removes completely empty rows and rows with blank/missing review text;
- trims and normalizes whitespace;
- optionally removes duplicate reviews (case/whitespace insensitive);
- optionally drops rows with any remaining missing value;
- displays a before/after cleaning report and allows downloading the cleaned CSV.

The cleaned dataset is passed to the existing downstream modules. This page does not run tokenization, stemming, lemmatization or POS tagging.
