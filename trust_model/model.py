"""The trained review model: past-only signals plus a text score, stacked into one probability.

It learns to predict Yelp's own `filtered` flag. That is not proof of fraud.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trust_model import features

ACCURACY_TARGET = 0.86  # the goal is 85%; one point of margin because the filtered share moves by year
FOLDS = 5


def _text_scorer():
    from trust_model.text import TextScorer
    return TextScorer()


def _logistic():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.03, max_iter=5000))


def _trees():
    return LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                          random_state=0, n_jobs=2, verbose=-1)


LEARNERS = {"logistic": (_logistic,), "lightgbm": (_trees,), "blend": (_logistic, _trees)}


def pick_cutoff(scores, labels, accuracy=ACCURACY_TARGET) -> float:
    """Lowest cutoff (most recall) whose accuracy still reaches `accuracy`; flag when score >= cutoff.

    If no cutoff reaches it, the most accurate one.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    # accuracy when flagging everything down to each position, only where the score changes
    correct = (labels == 0).sum() + np.cumsum(np.where(labels == 1, 1, -1))
    ends = np.flatnonzero(np.r_[np.diff(scores) != 0, True])
    share = correct[ends] / len(labels)
    good = ends[share >= accuracy]
    return float(scores[good[-1] if len(good) else ends[share.argmax()]])


class TrustModel:
    def __init__(self, learner="blend", columns=features.COLUMNS, use_text=True):
        self.learner, self.columns, self.use_text = learner, list(columns), use_text

    def fit(self, data, split):
        ids = pd.Index(split.train)
        X = features.build(data, ids)[self.columns]
        y = data.labels(ids).to_numpy()
        users = data.index.loc[ids, "user_id"].to_numpy()
        folds = list(GroupKFold(FOLDS, shuffle=True, random_state=0).split(X, y, users))
        if self.use_text:
            text_users = data.index.loc[split.train_text, "user_id"]
            out = np.empty(len(ids))
            for _, held in folds:
                # this text model has never seen a review by the reviewers it scores
                rest = split.train_text[~text_users.isin(users[held]).to_numpy()]
                scorer = _text_scorer()
                scorer.fit(data, rest)
                out[held] = scorer.score(data, ids[held])
            X = X.assign(text_score=out)
            self.text_ = _text_scorer()
            self.text_.fit(data, split.train_text)

        # cutoff from scores each row got from a model that did not train on its reviewer
        oof = np.empty(len(ids))
        for train, held in folds:
            oof[held] = self._predict([make().fit(X.iloc[train], y[train]) for make in LEARNERS[self.learner]],
                                      X.iloc[held])
        self.oof_ = pd.Series(oof, index=ids)
        self.cutoff = pick_cutoff(oof, y)
        self.models_ = [make().fit(X, y) for make in LEARNERS[self.learner]]
        self.typical_ = X.median()
        return self

    @staticmethod
    def _predict(models, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

    def _inputs(self, data, ids):
        X = features.build(data, ids)[self.columns]
        return X.assign(text_score=self.text_.score(data, pd.Index(ids))) if self.use_text else X

    def score(self, data, ids) -> np.ndarray:
        return self._predict(self.models_, self._inputs(data, ids))

    def explain(self, data, review_id, top=4) -> list[tuple[str, str, float]]:
        """The strongest reasons behind one score: (plain reason, "raises" or "lowers", strength 0-1).

        Strength is this reason's share of everything pushing the score either way.
        """
        X = self._inputs(data, [review_id])
        pushes = pd.Series(0.0, index=X.columns)
        for model in self.models_:  # log-odds contributions, averaged over the learners
            if isinstance(model, LGBMClassifier):
                part = model.predict(X, pred_contrib=True)[0][:-1]
            else:
                imputer, scaler, logistic = (step for _, step in model.steps)
                terms = scaler.transform(imputer.transform(X))[0] * logistic.coef_[0]
                part = terms[: X.shape[1]].copy()
                part[imputer.indicator_.features_] += terms[X.shape[1]:]  # "was missing" flags
            pushes += part / len(self.models_)
        row, reasons = X.iloc[0], {}
        for column, push in pushes.items():
            phrase = _phrase(column, row, self.typical_)
            reasons[phrase] = reasons.get(phrase, 0.0) + push
        total = sum(map(abs, reasons.values())) or 1.0
        best = sorted(reasons.items(), key=lambda item: -abs(item[1]))[:top]
        return [(phrase, "raises" if push > 0 else "lowers", round(float(abs(push) / total), 3))
                for phrase, push in best]


# (columns it covers, sentence). Columns that say the same thing share a sentence and are added up.
_REASONS = (
    (("text_score",), lambda r, t: "Wording is more like filtered reviews than is usual"
        if r["text_score"] > t["text_score"] else "Wording is like reviews that were kept"),
    (("rev_prior_log",), lambda r, t: _count("Reviewer had {} earlier reviews", r["rev_prior_log"])),
    (("rev_days_since_first_log", "rev_days_since_prev_log", "rev_min_gap_log"),
        lambda r, t: _ago("Reviewer", r["rev_days_since_prev_log"])),
    (("rev_tempo", "rev_last_7d", "rev_last_30d", "rev_max_in_7d", "rev_max_per_day", "rev_multi_day_share"),
        lambda r, t: "Reviewer's pace of posting" + _bursty(r)),
    (("rev_avg_rating", "rev_rating_std", "rev_extreme_share", "rev_same_rating_share", "rev_own_rating_dev",
      "rev_vs_biz_avg", "rev_vs_biz_abs"), lambda r, t: "Reviewer's past star ratings"),
    (("rev_quiet_biz_share",), lambda r, t: "How busy the places this reviewer reviewed before were"),
    (("rev_text_max_sim", "rev_text_mean_sim"), lambda r, t: "How closely the text repeats the reviewer's earlier ones"),
    (("biz_text_max_sim", "biz_text_mean_sim"), lambda r, t: "How closely the text echoes other reviews of this business"),
    (("biz_last_30d_log", "biz_last_90d_log", "biz_burst", "biz_shift_30d", "biz_shift_90d",
      "biz_days_since_prev_log"), lambda r, t: "Recent activity and rating changes at this business"),
    (("biz_recent_first_timer_share", "biz_recent_agreeing_first_timers"),
        lambda r, t: "How many of the business's recent reviewers were new"),
    (("biz_prior_log", "biz_days_since_first_log", "biz_rating_std", "biz_extreme_share"),
        lambda r, t: "The business's review history"),
    (("biz_avg_rating", "biz_own_minus_avg", "biz_own_dev"), lambda r, t: _versus(r)),
    (("own_rating", "own_extreme"), lambda r, t: f"Gives {r['own_rating']:.0f} stars"),
    (("own_len_log", "own_words_log"), lambda r, t: _count("Review is {} words long", r["own_words_log"])),
    (("own_exclaim_rate", "own_caps_share", "own_digit_share", "own_word_len", "own_sentence_len",
      "own_first_person", "own_second_person"), lambda r, t: "Writing style (punctuation, capitals, pronouns)"),
    (("own_weekend",), lambda r, t: "Posted on a weekend" if r["own_weekend"] else "Posted on a weekday"),
)
_SENTENCE = {column: say for columns, say in _REASONS for column in columns}


def _count(sentence, logged):
    return sentence.format("an unknown number of" if np.isnan(logged) else int(round(np.expm1(logged))))


def _ago(who, logged):
    if np.isnan(logged):
        return f"{who} has no earlier review on record"
    return f"{who} last posted {int(round(np.expm1(logged)))} days before this"


def _bursty(r):
    week = r.get("rev_last_7d", np.nan)
    return "" if np.isnan(week) else f" ({int(week)} other reviews in the week before)"


def _versus(r):
    gap = r.get("biz_own_minus_avg", np.nan)
    if np.isnan(gap):
        return "No earlier rating of this business to compare with"
    if abs(gap) < 0.5:
        return "Rating agrees with the business's average"
    return f"Rating is {abs(gap):.1f} stars {'above' if gap > 0 else 'below'} the business's average"


def _phrase(column, row, typical):
    return _SENTENCE[column](row, typical)
