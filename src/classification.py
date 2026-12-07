from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

def train_classifier(texts, labels, algorithm="Multinomial Naive Bayes", test_size=0.2):
    choices = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced")
    }
    X_train, X_test, y_train, y_test = train_test_split(
        texts.astype(str), labels.astype(str), test_size=test_size, random_state=42, stratify=labels.astype(str)
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=2)),
        ("classifier", choices[algorithm])
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, pred, average="macro", zero_division=0)
    }
    labels_order = sorted(set(y_test) | set(pred))
    cm = confusion_matrix(y_test, pred, labels=labels_order)
    return model, metrics, classification_report(y_test, pred, zero_division=0), cm, labels_order

def predict_review(model, text):
    return str(model.predict([text])[0])
