# Text Mining & NLP Studio

**An end-to-end web application for exploring, processing, representing, modelling, and classifying real-world text data.**

Text Mining & NLP Studio is an interactive Streamlit application that brings together the major stages of a Natural Language Processing (NLP) pipeline. It allows users to collect review data, clean and preprocess datasets, explore different text representation techniques, build statistical language models, train machine learning classifiers, and discover patterns in text.

The application is designed as a practical learning and experimentation platform for understanding how raw text is transformed into meaningful insights.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Application Architecture](#application-architecture)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Installation and Setup](#installation-and-setup)
6. [How to Use](#how-to-use)
7. [NLP Techniques Explained](#nlp-techniques-explained)
8. [Dataset Cleaning and Preprocessing](#dataset-cleaning-and-preprocessing)
9. [Model Evaluation](#model-evaluation)
10. [GloVe Installation](#glove-installation)
11. [Project Structure](#project-structure)
12. [Important Considerations](#important-considerations)
13. [Future Improvements](#future-improvements)

---

## Project Overview

The project follows five major stages of an NLP pipeline, with an additional analytics module.

| Stage | Module | Purpose |
|---|---|---|
| 01 | Text Mining & Data Collection | Collect text data from online sources or uploaded datasets |
| 02 | Text Preprocessing | Clean datasets and transform raw text into usable data |
| 03 | Text Representation | Convert text into numerical representations |
| 04 | Language Modelling | Learn word-sequence probabilities and predict subsequent words |
| 05 | Classification | Train models to categorize text and evaluate their performance |
| 06 | Insights & Analytics | Explore word frequencies, topics, and patterns |

### Application workflow

```mermaid
flowchart TD
    A["Data Collection / CSV Upload"] --> B["Dataset Cleaning"]
    B --> C["Text Preprocessing"]
    C --> D["Text Representation"]
    D --> E["Language Modelling"]
    D --> F["Text Classification"]
    C --> G["Insights & Analytics"]
    E --> H["Results & Predictions"]
    F --> H
    G --> H
```

---

## Key Features

### 1. Text Mining & Data Collection

Collect review data from supported online sources or upload your own CSV dataset.

- Collect customer reviews using a supported source.
- Configure the number of reviews to collect.
- Import custom CSV datasets.
- Inspect collected records.
- Export raw datasets for further analysis.

### 2. Text Preprocessing

Prepare raw text for NLP tasks through a structured cleaning and preprocessing pipeline.

**Dataset-level cleaning**
- Remove completely empty rows.
- Remove records with missing or blank review text.
- Normalize unnecessary spaces and line breaks.
- Identify and remove duplicate reviews.
- Optionally remove rows containing remaining missing values.
- Generate before-and-after cleaning reports.

**Text-level preprocessing**
- Lowercasing
- HTML tag removal
- URL removal
- Special character and noise removal
- Contraction expansion
- Sentence tokenization
- Word tokenization
- Stopword removal
- Stemming
- Lemmatization
- Part-of-Speech (POS) tagging
- Integer encoding
- Sequence padding

### 3. Text Representation

Explore how natural language can be converted into numerical vectors that machine learning algorithms can understand.

Available techniques:

- Bag of Words (BoW)
- Term Frequency–Inverse Document Frequency (TF-IDF)
- Word2Vec – CBOW
- Word2Vec – Skip-Gram
- FastText
- GloVe embeddings

Compare different representations and understand how vocabulary, word frequency, and semantic relationships influence text features.

### 4. Language Modelling

Build statistical language models that estimate the probability of word sequences.

Included models:

- Unigram
- Bigram
- Trigram
- Add-one (Laplace) smoothing
- Next-word prediction

Experiment with how the context of preceding words influences the probability of the next word.

### 5. Text Classification

Train machine learning models to classify text into different categories.

Included algorithms:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

For sentiment classification, review ratings can be converted into weak labels:

| Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

The application can evaluate classification performance using standard metrics and visualizations.

### 6. Insights & Analytics

Explore the dataset through visual and statistical analysis.

- Word-frequency analysis
- Most frequently occurring words
- Word-cloud generation
- Latent Dirichlet Allocation (LDA)
- Topic discovery
- Dataset-level insights

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Web Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| NLP | NLTK, spaCy |
| Machine Learning | Scikit-learn |
| Word Embeddings | Gensim, GloVe |
| Deep Learning Dependencies | TensorFlow / Keras, if used by enabled modules |
| Visualization | Plotly, Matplotlib |
| Text Visualization | WordCloud |
| Data Collection | Source-specific collection library |

**Modeling philosophy:** The core representation and modelling workflow focuses on classical NLP methods, including BoW, TF-IDF, Word2Vec, FastText, GloVe, statistical n-grams, and traditional machine learning classifiers. It does not depend on BERT, transformer embeddings, or hosted LLM APIs.

---

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version
- pip package manager
- VS Code or another Python IDE
- Internet connection for dependency installation and online data collection

### Step 1: Clone or download the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd text_mining_nlp_studio
```

Alternatively, extract the downloaded ZIP and open the extracted folder in your terminal.

### Step 2: Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If spaCy's English model is required:

```bash
python -m spacy download en_core_web_sm
```

### Step 4: Launch the application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## How to Use

### Step 1 — Collect or upload data

Open **Text Mining & Data Collection**.

- Enter a supported source URL, if URL collection is enabled.
- Configure the collection limit.
- Start collection.
- Alternatively, upload your own CSV file.

Example Google Play listing:

```text
https://play.google.com/store/apps/details?id=com.spotify.music
```

### Step 2 — Clean the dataset

Open **Text Preprocessing**.

- Select the review-text column.
- Remove missing and empty reviews.
- Remove duplicate records if required.
- Inspect the cleaning report.
- Download the cleaned CSV.

### Step 3 — Preprocess the text

Apply the available text-processing operations.

Explore the changes made to the original text and compare the intermediate outputs.

### Step 4 — Explore text representations

Open **Text Representation**.

Experiment with BoW, TF-IDF, Word2Vec, FastText, and GloVe.

### Step 5 — Train a language model

Open **Language Model**.

Train unigram, bigram, or trigram models and experiment with next-word prediction.

### Step 6 — Train a classifier

Open **Classification**.

- Select a classification algorithm.
- Configure the training parameters, if available.
- Train the model.
- Inspect evaluation metrics and predictions.

### Step 7 — Explore insights

Open **Insights** to discover frequent words, visualize word clouds, and explore topics using LDA.

---

## NLP Techniques Explained

| Technique | What it does |
|---|---|
| Bag of Words | Represents documents using word occurrence counts |
| TF-IDF | Gives higher importance to words that are informative within a document |
| Word2Vec CBOW | Predicts a target word using surrounding words |
| Word2Vec Skip-Gram | Predicts surrounding words using a target word |
| FastText | Learns word representations using character n-grams |
| GloVe | Learns word vectors from global word co-occurrence statistics |
| Unigram | Models individual word probabilities |
| Bigram | Models the probability of a word given the previous word |
| Trigram | Models the probability of a word given the previous two words |
| Naive Bayes | Uses Bayes' theorem for probabilistic classification |
| Logistic Regression | Learns class probabilities using a linear decision function |
| Linear SVM | Finds a decision boundary that separates classes |
| LDA | Discovers latent topics from collections of documents |

---

## Dataset Cleaning and Preprocessing

A reliable NLP pipeline begins with a reliable dataset.

The application separates dataset-level cleaning from linguistic preprocessing.

### Dataset-level cleaning

| Operation | Example |
|---|---|
| Remove empty rows | Entirely missing records |
| Remove missing reviews | `NaN` in the review column |
| Remove blank text | `""` or whitespace-only reviews |
| Normalize whitespace | `"This   app   works"` → `"This app works"` |
| Remove duplicates | Repeated review text |
| Handle missing metadata | Optional removal or replacement |

The cleaning report compares the dataset before and after processing, including the number of records removed and remaining missing values.

### Linguistic preprocessing

After dataset cleaning, the text can undergo tokenization, stopword removal, stemming, lemmatization, POS tagging, integer encoding, and padding.

**Important:** Keep the original review text available so that processed text can be compared with the source.

---

## Model Evaluation

Classification performance should be evaluated using more than accuracy alone.

The recommended metrics are:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix

For a fair comparison:

1. Use a stratified train/test split.
2. Set a fixed random seed.
3. Check for class imbalance.
4. Remove duplicate or near-duplicate records where appropriate.
5. Fit vectorizers only on training data.
6. Apply the fitted vectorizer to test data using `transform()`.
7. Avoid data leakage during model training and evaluation.

---

## GloVe Installation

GloVe is a pretrained word-embedding technique based on global word co-occurrence statistics.

It is not automatically downloaded with the application.

### Download GloVe

Official project page:

https://nlp.stanford.edu/projects/glove/

For a lightweight starting point, download:

```text
glove.6B.100d.txt
```

Create a `models` folder in the project directory:

```text
text_mining_nlp_studio/
└── models/
    └── glove.6B.100d.txt
```

Select the corresponding file path in the Text Representation module.

**Note:** GloVe files can require considerable memory. Start with a smaller embedding dimension if your machine has limited resources.

---

## Project Structure

The following is a suggested logical structure. Refer to the actual repository for the exact filenames and modules.

```text
text_mining_nlp_studio/
│
├── app.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── text_representation.py
│   ├── language_model.py
│   ├── classification.py
│   └── insights.py
│
├── src/
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── language_models.py
│   ├── classifiers.py
│   └── evaluation.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
└── assets/
```

---

## Important Considerations

- Online data collection depends on the source, its availability, and its terms of service.
- Google Play collection is not an official guarantee of access to all reviews. Collection limits, pagination, and rate limits may affect the result.
- Rating-derived sentiment labels are weak labels, not manually verified sentiment annotations.
- A three-star review is not necessarily neutral in its actual wording.
- Negation terms such as `not`, `no`, and `nor` should generally be preserved during stopword removal.
- Word2Vec, FastText, and GloVe are static word embeddings; they do not produce contextual embeddings like BERT.
- Statistical n-gram models demonstrate probabilistic language modelling, not modern large-language-model generation.
- Do not compare classifiers without considering class balance, data leakage, and label quality.

---

## Future Improvements

Potential extensions to the project include:

- LSTM-based sentiment classification.
- Embedding-based classification using pretrained GloVe vectors.
- Interactive comparison of BoW, TF-IDF, and word embeddings.
- Model performance comparison dashboards.
- More advanced topic modelling.
- Additional supported review-data sources.
- Exportable experiment reports.
- Model saving and loading for repeatable experiments.

These are planned extensions unless already implemented in the application.

---

## Academic Workflow

For a reproducible experiment:

1. Record the original dataset and collection date.
2. Document the number of collected records.
3. Perform and report dataset cleaning.
4. Preserve the original text alongside processed versions.
5. Document the representation technique and model parameters.
6. Use a fixed random seed.
7. Evaluate with macro precision, recall, F1-score, and a confusion matrix.
8. Record limitations and possible sources of bias.

---

## Project Objective

The main objective of Text Mining & NLP Studio is to demonstrate the complete journey from raw text to meaningful information.

Rather than treating NLP as a single algorithm, this project presents it as a sequence of connected stages: data collection, cleaning, preprocessing, representation, language modelling, classification, and interpretation.

**Built with Python and Streamlit for practical exploration of Natural Language Processing.**
