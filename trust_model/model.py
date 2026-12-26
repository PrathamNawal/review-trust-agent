"""The trained review model: a text score plus signals from the reviewer's past, in small boosted trees.

It learns to predict Yelp's own `filtered` flag. That is not proof of fraud.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from trust_model import features

# The cutoff aims above the 85% accuracy goal at the higher end of the usual filtered share (12-14%,
# 16% in 2013), because that share moves between years and the scores come from earlier ones.
FILTERED_SHARE, ACCURACY_FLOOR = 0.14, 0.855
FOLDS = 5


def _text_scorer():
    from trust_model.text import TextScorer
    return TextScorer()


def _trees():
    return LGBMClassifier(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                          random_state=0, n_jobs=2, verbose=-1)


def pick_cutoff(labels, scores, share=FILTERED_SHARE, floor=ACCURACY_FLOOR) -> float:
    """Cutoff (flag when score >= cutoff) with the most recall whose accuracy, at a filtered share of
    `share`, stays at least `floor`. Uses the true- and false-positive rates, so it does not depend on
    the share among the rows it was chosen on. Flags nothing if no cutoff qualifies."""
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    labels, scores = labels[order], scores[order]
    recall = np.cumsum(labels) / labels.sum()
    false_rate = np.cumsum(1 - labels) / (1 - labels).sum()
    ends = np.r_[np.diff(scores) != 0, True]  # tied scores are flagged together
    good = np.flatnonzero(ends & (share * recall + (1 - share) * (1 - false_rate) >= floor))
    if not len(good):
        return float(np.nextafter(scores[0], np.inf))
    return float(scores[good[np.argmax(recall[good])]])


class TrustModel:
    def fit(self, data, split) -> "TrustModel":
        ids = pd.Index(split.train)
        X = features.build(data, ids)
        y = data.labels(ids).to_numpy()
        users = data.index.loc[ids, "user_id"].to_numpy()
        folds = list(GroupKFold(FOLDS, shuffle=True, random_state=0).split(X, y, users))

        text_users = data.index.loc[split.train_text, "user_id"]
        text = np.empty(len(ids))
        for _, held in folds:
            # this text model has never seen a review by the reviewers it scores
            rest = split.train_text[~text_users.isin(users[held]).to_numpy()]
            text[held] = _text_scorer().fit(data, rest).score(data, ids[held])
        X = X.assign(text_score=text)

        # cutoff from scores each row got from trees that did not train on its reviewer
        oof = np.empty(len(ids))
        for train, held in folds:
            oof[held] = _trees().fit(X.iloc[train], y[train]).predict_proba(X.iloc[held])[:, 1]
        self.cutoff = pick_cutoff(y, oof)
        self.text_ = _text_scorer().fit(data, split.train_text)
        self.trees_ = _trees().fit(X, y)
        self.typical_ = X.median()
        return self

    def _inputs(self, data, ids):
        return features.build(data, ids).assign(text_score=self.text_.score(data, pd.Index(ids)))

    def score(self, data, ids) -> np.ndarray:
        return self.trees_.predict_proba(self._inputs(data, ids))[:, 1]

    def explain(self, data, review_id, top=4) -> list[tuple[str, str, float]]:
        """The strongest reasons behind one score: (plain reason, "raises" or "lowers", strength 0-1).

        Strength is this reason's share of everything pushing the score either way.
        """
        X = self._inputs(data, [review_id])
        pushes = pd.Series(self.trees_.predict(X, pred_contrib=True)[0][:-1], index=X.columns)  # log-odds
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
        lambda r, t: _ago(r)),
    (("rev_tempo", "rev_last_7d", "rev_last_30d", "rev_max_in_7d", "rev_max_per_day", "rev_multi_day_share"),
        lambda r, t: "Reviewer's pace of posting" + _bursty(r)),
    (("rev_avg_rating", "rev_rating_std", "rev_extreme_share", "rev_same_rating_share", "rev_own_rating_dev"),
        lambda r, t: "Reviewer's past star ratings"),
    (("rev_text_max_sim", "rev_text_mean_sim"), lambda r, t: "How closely the text repeats the reviewer's earlier ones"),
)
_SENTENCE = {column: say for columns, say in _REASONS for column in columns}


def _count(sentence, logged):
    return sentence.format("an unknown number of" if np.isnan(logged) else int(round(np.expm1(logged))))


def _ago(r):
    return f"Reviewer last posted {int(round(np.expm1(r['rev_days_since_prev_log'])))} days before this"


def _bursty(r):
    week = r.get("rev_last_7d", np.nan)
    return "" if np.isnan(week) else f" ({int(week)} other reviews in the week before)"


def _phrase(column, row, typical):
    if column.startswith("rev_"):  # with no history, every reviewer signal says that one thing
        if np.isnan(row["rev_prior_log"]):
            return "Reviewer's history is not available"
        if row["rev_prior_log"] == 0:
            return "Reviewer has no earlier review on record"
    return _SENTENCE[column](row, typical)
