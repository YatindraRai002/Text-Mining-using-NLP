from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def build_tfidf(documents, max_features=3000, use_bow=False):
    vectorizer = CountVectorizer(max_features=max_features, ngram_range=(1,2), min_df=2) if use_bow else TfidfVectorizer(max_features=max_features, ngram_range=(1,2), min_df=2)
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix, vectorizer.get_feature_names_out().tolist()

def _tokenize_docs(documents):
    return [str(d).lower().split() for d in documents if str(d).strip()]

def train_word2vec(documents, vector_size=100, window=5, sg=0):
    from gensim.models import Word2Vec
    sentences = _tokenize_docs(documents)
    return Word2Vec(sentences=sentences, vector_size=vector_size, window=window, min_count=2, workers=4, sg=int(sg), epochs=15)

def train_fasttext(documents, vector_size=100, window=5, sg=0):
    from gensim.models import FastText
    sentences = _tokenize_docs(documents)
    return FastText(sentences=sentences, vector_size=vector_size, window=window, min_count=2, workers=4, sg=int(sg), epochs=15)

def load_glove(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}. Download a Stanford GloVe text file and place it there.")
    vectors = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) < 10: continue
            word = parts[0]
            try: vectors[word] = np.asarray(parts[1:], dtype=np.float32)
            except ValueError: continue
    return vectors

def document_vectors(documents, vectors, dimension=None):
    if dimension is None:
        dimension = len(next(iter(vectors.values())))
    result = []
    for doc in documents:
        words = str(doc).split()
        found = [vectors[w] for w in words if w in vectors]
        result.append(np.mean(found, axis=0) if found else np.zeros(dimension))
    return np.asarray(result)
