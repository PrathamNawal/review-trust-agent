"""Signals about a reviewer's past, each built from rows dated strictly before the review.

All are NaN unless the reviewer is a sample reviewer: everyone else's history in the index is cut off.
`filtered`, ids and row order are never used (ids only group rows; selections keep same-day ties).

The review's own wording, rating and style are scored by trust_model.text, not here.

There are deliberately no business signals. The index keeps only each business's 60 most recent rows,
whatever their date, so how many earlier rows a business has depends on how many came later. That is
information from the future. Measured on development folds they added nothing (AUROC +0.002).
The same kind of limit touches the few sample reviewers with over 40 rows; see the dev report.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

RECENT_OWN = 20  # how many of the reviewer's recent texts a review is compared with
_HASH = HashingVectorizer(n_features=2**18, alternate_sign=False, stop_words="english")
_DAY = np.timedelta64(1, "D")


class _Index:
    """Plain arrays and per-reviewer row positions, built once per Data object."""

    def __init__(self, data):
        df = data.index
        self.ids = df.index
        self.day = ((df["date"].values - np.datetime64("2000-01-01")) // _DAY).astype(np.int64)
        self.rating = df["rating"].to_numpy(float)
        self.text = df["review_text"].to_numpy(object)
        self.user = df["user_id"].to_numpy()
        self.by_user = self._groups(self.user)
        self.true_history = set(df.loc[data.sample_ids, "user_id"])

    def _groups(self, key):
        """{reviewer: (row positions sorted by day, their days)}."""
        order = np.lexsort((self.day, key))
        cuts = np.flatnonzero(np.diff(key[order])) + 1
        return {key[g[0]]: (g, self.day[g]) for g in np.split(order, cuts)}

    def past(self, user, day):
        """Rows of this reviewer dated strictly before `day`, oldest first."""
        rows, days = self.by_user[user]
        return rows[: np.searchsorted(days, day)]

    def recent(self, rows, n):
        """The last n rows, plus any sharing the oldest kept day, so row order cannot matter."""
        if len(rows) <= n:
            return rows
        return rows[np.searchsorted(self.day[rows], self.day[rows[-n]]):]


def _index(data) -> _Index:
    if not hasattr(data, "_trust_index"):
        data._trust_index = _Index(data)
    return data._trust_index


def _reviewer(ix, i, past):
    day, rating, n = ix.day[i], ix.rating[i], len(past)
    out = {"rev_prior_log": np.log1p(n)}
    if not n:
        return out
    days, ratings = ix.day[past], ix.rating[past]
    ages = day - days
    per_day = np.unique(days, return_counts=True)[1]
    out.update({
        "rev_days_since_first_log": np.log1p(ages[0]),
        "rev_days_since_prev_log": np.log1p(ages[-1]),
        "rev_tempo": n / max(ages[0], 1),
        "rev_min_gap_log": np.log1p(np.diff(days).min()) if n > 1 else np.nan,
        "rev_last_7d": int((ages <= 7).sum()),
        "rev_last_30d": int((ages <= 30).sum()),
        "rev_max_in_7d": int((np.searchsorted(days, days + 7) - np.arange(n)).max()),
        "rev_max_per_day": int(per_day.max()),
        "rev_multi_day_share": float((per_day > 1).mean()),
        "rev_avg_rating": ratings.mean(),
        "rev_rating_std": ratings.std(),
        "rev_extreme_share": np.isin(ratings, (1.0, 5.0)).mean(),
        "rev_same_rating_share": (ratings == rating).mean(),
        "rev_own_rating_dev": abs(rating - ratings.mean()),
    })
    return out


def build(data, ids) -> pd.DataFrame:
    """One row of signals per review id, indexed by review id."""
    ix = _index(data)
    positions = ix.ids.get_indexer(pd.Index(ids))
    if (positions < 0).any():
        raise KeyError("review id not in the index")
    rows, earlier = [], []
    for i in positions:
        row, past = {}, None
        if ix.user[i] in ix.true_history:
            past = ix.past(ix.user[i], ix.day[i])
            row.update(_reviewer(ix, i, past))
            past = ix.recent(past, RECENT_OWN)
        rows.append(row)
        earlier.append(past)

    # similarity: hashed word counts need no fitted vocabulary, so nothing can leak through one
    needed = np.unique(np.concatenate([positions] + [past for past in earlier if past is not None]))
    vectors = _HASH.transform(ix.text[needed])
    for row, i, past in zip(rows, positions, earlier):
        if past is not None and len(past):
            mine = vectors[np.searchsorted(needed, i)]
            sims = (vectors[np.searchsorted(needed, past)] @ mine.T).toarray().ravel()
            row["rev_text_max_sim"], row["rev_text_mean_sim"] = sims.max(), sims.mean()
    return pd.DataFrame(rows, index=pd.Index(ids, name=data.index.index.name), columns=list(COLUMNS), dtype=float)


COLUMNS = (
    "rev_prior_log", "rev_days_since_first_log", "rev_days_since_prev_log", "rev_tempo", "rev_min_gap_log",
    "rev_last_7d", "rev_last_30d", "rev_max_in_7d", "rev_max_per_day", "rev_multi_day_share",
    "rev_avg_rating", "rev_rating_std", "rev_extreme_share", "rev_same_rating_share", "rev_own_rating_dev",
    "rev_text_max_sim", "rev_text_mean_sim",
)
