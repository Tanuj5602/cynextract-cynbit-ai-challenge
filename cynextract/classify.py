"""Document-type classifier: char n-gram TF-IDF + logistic regression.
Character n-grams make it robust to OCR typos (e.g. "Tenaut", "lnvoice")."""
from __future__ import annotations

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class DocClassifier:
    def __init__(self):
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True, min_df=2),
            LogisticRegression(C=10, max_iter=2000))
        self.fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> "DocClassifier":
        self.model.fit(texts, labels)
        self.fitted = True
        return self

    def predict(self, text: str) -> tuple[str, float]:
        p = self.model.predict_proba([text])[0]
        i = p.argmax()
        return str(self.model.classes_[i]), float(p[i])

    def save(self, path): joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        c = cls(); c.model = joblib.load(path); c.fitted = True; return c
