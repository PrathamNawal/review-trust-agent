"""The earlier logistic-regression baselines (branch `baseline-model`) behind the model interface.

"baseline17" uses the 17 evidence features; "baseline39" adds 21 reviewer, business and style features
and a words-only text model's score. Features use only reviews dated before the one described and never
read a label. Everything fitted (imputer, scaler, vocabulary, weights) is fitted on `split.train`.
Two changes from the branch: C is fixed at the value it chose on 2013 (so 2013 results lean in the
baseline's favour), and the text score's out-of-fold folds are grouped by reviewer.

    python -m trust_model.baseline    # development folds only
"""

import hashlib
import math
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dashboard.evidence import build_time_aware_evidence, prior_rows
from scripts.tools import ToolBox
from trust_model.data import ROOT

CACHE_DIR = ROOT / "data" / "trust_cache"
CACHE_VERSION = 1  # bump when a feature changes
C = 10.0
NAMES = ("baseline17", "baseline39")


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float("nan")
    return float(value)


def _log1p(value):
    return float("nan") if math.isnan(value) else math.log1p(max(value, 0.0))


def _original_features(toolbox, review):
    """The 17 features, NaN where the evidence is absent."""
    evidence = build_time_aware_evidence(toolbox, review)
    reviewer, business = evidence["reviewer_history"], evidence["business_trend"]
    reviewer_text = evidence["reviewer_text_similarity"]
    business_text = evidence["business_text_similarity"]
    rating = float(review["rating"])
    business_avg = _num(business.get("avg_rating_overall"))
    burst = _num(business.get("burst_ratio"))
    return {
        "own_rating": rating,
        "own_text_len_log": math.log1p(len(str(review["review_text"]))),
        "reviewer_prior_reviews_log": _log1p(_num(reviewer.get("other_review_count"))),
        "reviewer_avg_rating": _num(reviewer.get("avg_rating")),
        "reviewer_rating_std": _num(reviewer.get("rating_std")),
        "reviewer_min_gap_days_log": _log1p(_num(reviewer.get("min_gap_days_between_reviews"))),
        "reviewer_max_in_7_days": _num(reviewer.get("max_reviews_in_any_7_day_window")),
        "reviewer_text_max_sim": _num(reviewer_text.get("max_similarity")),
        "reviewer_text_avg_sim": _num(reviewer_text.get("avg_similarity")),
        "business_prior_reviews_log": _log1p(_num(business.get("other_review_count"))),
        "business_avg_rating": business_avg,
        "business_reviews_in_window": _num(business.get("reviews_in_window")),
        "business_window_avg_rating": _num(business.get("avg_rating_in_window")),
        "business_burst_ratio": min(burst, 10.0) if not math.isnan(burst) else burst,
        "own_rating_minus_business_avg": rating - business_avg,
        "business_text_max_sim": _num(business_text.get("max_similarity")),
        "business_text_avg_sim": _num(business_text.get("avg_similarity")),
    }


def _extra_features(toolbox, review):
    date, rating = pd.Timestamp(review["date"]), float(review["rating"])
    reviewer = prior_rows(toolbox, "user_id", review["user_id"], date)
    business = prior_rows(toolbox, "prod_id", review["prod_id"], date)
    text = str(review["review_text"])
    words = text.split()
    nan = float("nan")
    n, m = len(reviewer), len(business)
    ratings, b_ratings = reviewer["rating"], business["rating"]
    return {
        "reviewer_prior_0": float(n == 0), "reviewer_prior_1": float(n == 1),
        "reviewer_prior_2_3": float(2 <= n <= 3), "reviewer_prior_4_9": float(4 <= n <= 9),
        "reviewer_days_since_first_log": math.log1p((date - reviewer["date"].min()).days) if n else nan,
        "reviewer_days_since_last_log": math.log1p((date - reviewer["date"].max()).days) if n else nan,
        "reviewer_extreme_share": float(ratings.isin([1.0, 5.0]).mean()) if n else nan,
        "reviewer_same_rating_share": float((ratings == rating).mean()) if n else nan,
        "reviewer_own_rating_deviation": abs(rating - float(ratings.mean())) if n else nan,
        "business_days_since_first_log": math.log1p((date - business["date"].min()).days) if m else nan,
        "business_rating_std": float(b_ratings.std()) if m > 1 else nan,
        "business_extreme_share": float(b_ratings.isin([1.0, 5.0]).mean()) if m else nan,
        "business_reviews_last_30d_log": math.log1p(int(((date - business["date"]).dt.days <= 30).sum())) if m else nan,
        "business_own_rating_deviation": abs(rating - float(b_ratings.mean())) if m else nan,
        "own_word_count_log": math.log1p(len(words)),
        "own_exclamations": float(text.count("!")),
        "own_caps_share": sum(ch.isupper() for ch in text) / max(len(text), 1),
        "own_digit_share": sum(ch.isdigit() for ch in text) / max(len(text), 1),
        "own_avg_word_len": float(np.mean([len(w) for w in words])) if words else nan,
        "own_sentences_log": math.log1p(sum(text.count(c) for c in ".!?")),
        "own_weekend": float(date.weekday() >= 5),
    }


def build_features(data, ids, cache_dir=CACHE_DIR) -> pd.DataFrame:
    """38 features per id (the 39th is the text score, which depends on the training rows). Cached on disk,
    in a file tied to the index contents (labels excluded)."""
    unlabelled = data.index.drop(columns="filtered")
    digest = hashlib.sha256(pd.util.hash_pandas_object(unlabelled).values.tobytes()).hexdigest()[:12]
    path = cache_dir / f"baseline-v{CACHE_VERSION}-{digest}.pkl"
    cached = pd.read_pickle(path) if path.exists() else pd.DataFrame()
    missing = pd.Index(ids).difference(cached.index)
    if len(missing):
        toolbox = ToolBox({"df": unlabelled,
                           "by_user": {k: list(v) for k, v in unlabelled.groupby("user_id").groups.items()},
                           "by_prod": {k: list(v) for k, v in unlabelled.groupby("prod_id").groups.items()}})
        rows = []
        for review_id in missing:
            review = toolbox.get_review(review_id)
            rows.append({**_original_features(toolbox, review), **_extra_features(toolbox, review)})
        cached = pd.concat([cached, pd.DataFrame(rows, index=missing)])
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        cached.to_pickle(partial)
        partial.replace(path)
    return cached.loc[pd.Index(ids)]


def _text_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True),
                         LogisticRegression(C=1.0, max_iter=2000))


class Baseline:
    def __init__(self, name="baseline39", cache_dir=CACHE_DIR):
        if name not in NAMES:
            raise ValueError(f"name must be one of {NAMES}")
        self.name, self.cache_dir = name, cache_dir

    def fit(self, data, split) -> "Baseline":
        ids = split.train
        y = data.labels(ids).to_numpy()
        x = build_features(data, ids, self.cache_dir)
        if self.name == "baseline17":
            x = x.iloc[:, :17]
        else:
            texts = data.index.loc[ids, "review_text"].to_numpy(dtype=object)
            users = data.index.loc[ids, "user_id"].to_numpy()
            oof = np.zeros(len(ids))  # no row's score comes from a text model that saw its reviewer
            for fit_rows, out_rows in GroupKFold(5).split(texts, y, users):
                oof[out_rows] = _text_model().fit(texts[fit_rows], y[fit_rows]).predict_proba(texts[out_rows])[:, 1]
            self.text = _text_model().fit(texts, y)
            x = x.assign(text_model_score=oof)
        self.model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                   LogisticRegression(C=C, max_iter=2000)).fit(x, y)
        return self

    def score(self, data, ids) -> np.ndarray:
        x = build_features(data, ids, self.cache_dir)
        if self.name == "baseline17":
            x = x.iloc[:, :17]
        else:
            x = x.assign(text_model_score=self.text.predict_proba(
                data.index.loc[ids, "review_text"].to_numpy(dtype=object))[:, 1])
        return self.model.predict_proba(x)[:, 1]


def main():
    from trust_model.data import Data
    from trust_model.metrics import cutoff_for_accuracy, summary

    data = Data.load()
    folds = data.folds()
    for name in NAMES:
        cutoff = None
        for i, split in enumerate(folds):
            y = data.labels(split.test).to_numpy()
            score = Baseline(name).fit(data, split).score(data, split.test)
            if i == 0:
                cutoff = cutoff_for_accuracy(y, score, 0.85)
            s = summary(y, score, cutoff)
            print(f"{name} fold {split.name}: n={s['n']} AUROC={s['auroc']:.3f} AP={s['average_precision']:.3f} "
                  f"cutoff={cutoff:.3f} ({'chosen here' if i == 0 else 'from 2012'}) recall={s['recall']:.1%} "
                  f"precision={s['precision'] or 0:.1%} accuracy={s['accuracy']:.1%} queue={s['queue_share']:.1%} "
                  f"flag-nothing accuracy={1 - y.mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
