"""Score a review from its own text, star rating and writing style. Nothing about the reviewer.

Higher means more like the reviews Yelp's filter removed (which is not proof of fraud).
"""

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_WORD = re.compile(r"[A-Za-z']+")
_FIRST = {"i", "i'm", "i've", "i'd", "i'll", "me", "my", "mine", "we", "our", "us"}


def style(text: str, rating: float) -> list[float]:
    """Length, capitals, punctuation, numbers, first-person use, specifics and the rating."""
    words = _WORD.findall(text)
    low = [w.lower() for w in words]
    n, chars = max(len(words), 1), max(len(text), 1)
    sentences = max(len(re.findall(r"[.!?]+", text)), 1)
    return [
        np.log1p(len(words)),
        sum(map(len, words)) / n,
        len(set(low)) / n,
        n / sentences / 20,
        sum(c.isupper() for c in text) / chars * 10,
        sum(len(w) > 1 and w.isupper() for w in words) / n * 10,
        text.count("!") / sentences,
        text.count("?") / sentences,
        text.count(",") / n * 10,
        text.count("...") / sentences,
        sum(c.isdigit() for c in text) / chars * 10,
        float("$" in text),
        sum(w in _FIRST for w in low) / n * 10,
        np.log1p(text.count("\n")),
        (rating - 3) / 2,
        float(rating == 5),
        float(rating == 1),
    ]


class TextScorer:
    """Word and character TF-IDF plus style features, into one logistic regression."""

    def __init__(self, c: float = 1.0):
        self.c = c

    def fit(self, data, ids) -> "TextScorer":
        rows = data.index.loc[ids]
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                     max_features=100_000, sublinear_tf=True)
        text = rows["review_text"].fillna("")
        self.words.fit(text)
        self.chars.fit(text)
        self.model = LogisticRegression(C=self.c, max_iter=2000)
        self.model.fit(self._matrix(rows), data.labels(ids))
        return self

    def score(self, data, ids) -> np.ndarray:
        return self.model.predict_proba(self._matrix(data.index.loc[ids]))[:, 1]

    def _matrix(self, rows):
        text = rows["review_text"].fillna("")
        extra = np.array([style(t, r) for t, r in zip(text, rows["rating"])])
        return sparse.hstack([self.words.transform(text), self.chars.transform(text),
                              sparse.csr_matrix(extra * 0.5)], format="csr")
