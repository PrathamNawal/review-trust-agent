"""Signals about one review, each built from that review plus rows dated strictly before it.

Prefixes name the family: own_ (the review itself), rev_ (the reviewer's past), biz_ (the business's past).
rev_ is NaN unless the reviewer is a sample reviewer: everyone else's history in the index is cut off.
`filtered`, ids and row order are never used (ids only group rows; selections keep same-day ties).

One limit of the data, not fixable here: the index keeps only each business's most recent reviews, so
which old business rows survive depends on how busy the business was later.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

RECENT_OWN, RECENT_BIZ = 20, 40  # how many recent texts a review is compared with
FAMILIES = ("own", "rev", "biz")
_HASH = HashingVectorizer(n_features=2**18, alternate_sign=False, stop_words="english")
_DAY = np.timedelta64(1, "D")


class _Index:
    """Plain arrays and per-reviewer / per-business row positions, built once per Data object."""

    def __init__(self, data):
        df = data.index
        self.ids = df.index
        self.day = ((df["date"].values - np.datetime64("2000-01-01")) // _DAY).astype(np.int64)
        self.rating = df["rating"].to_numpy(float)
        self.text = df["review_text"].to_numpy(object)
        self.user = df["user_id"].to_numpy()
        self.prod = df["prod_id"].to_numpy()
        self.weekday = df["date"].dt.day_of_week.to_numpy()
        self.by_user = self._groups(self.user)
        self.by_prod = self._groups(self.prod)
        self.true_history = set(df.loc[data.sample_ids, "user_id"])
        # the reviewer had no earlier row than this one (only looks backwards from each row)
        first = df.groupby("user_id")["date"].transform("min")
        self.first_timer = (df["date"] == first).to_numpy()

    def _groups(self, key):
        """{key: (row positions sorted by day, their days)}."""
        order = np.lexsort((self.day, key))
        cuts = np.flatnonzero(np.diff(key[order])) + 1
        return {key[g[0]]: (g, self.day[g]) for g in np.split(order, cuts)}

    def past(self, groups, key, day):
        """Rows of this reviewer or business dated strictly before `day`, oldest first."""
        rows, days = groups[key]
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


def _own(ix, i):
    text = str(ix.text[i])
    words = text.split()
    bare = [w.strip(".,!?;:\"'()").lower() for w in words]
    n_chars, n_words = max(len(text), 1), max(len(words), 1)
    return {
        "own_rating": ix.rating[i],
        "own_extreme": float(ix.rating[i] in (1.0, 5.0)),
        "own_len_log": np.log1p(len(text)),
        "own_words_log": np.log1p(len(words)),
        "own_exclaim_rate": text.count("!") / n_words,
        "own_caps_share": sum(c.isupper() for c in text) / n_chars,
        "own_digit_share": sum(c.isdigit() for c in text) / n_chars,
        "own_word_len": sum(map(len, words)) / n_words,
        "own_sentence_len": len(words) / max(sum(text.count(c) for c in ".!?"), 1),
        "own_first_person": sum(w in ("i", "my", "me", "we", "our", "us") for w in bare) / n_words,
        "own_second_person": sum(w in ("you", "your") for w in bare) / n_words,
        "own_weekend": float(ix.weekday[i] >= 5),
    }


def _reviewer(ix, i, past):
    day, rating, n = ix.day[i], ix.rating[i], len(past)
    out = {"rev_prior_log": np.log1p(n)}
    if not n:
        return out
    days, ratings = ix.day[past], ix.rating[past]
    ages = day - days
    per_day = np.unique(days, return_counts=True)[1]
    # each past rating against what that business averaged before today, without this reviewer
    gaps, quiet = [], []
    for row in past:
        others = ix.past(ix.by_prod, ix.prod[row], day)
        others = others[ix.user[others] != ix.user[i]]
        quiet.append(len(others) <= 2)
        if len(others):
            gaps.append(ix.rating[row] - ix.rating[others].mean())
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
        "rev_vs_biz_avg": np.mean(gaps) if gaps else np.nan,
        "rev_vs_biz_abs": np.mean(np.abs(gaps)) if gaps else np.nan,
        "rev_quiet_biz_share": np.mean(quiet),
    })
    return out


def _business(ix, i, past):
    day, rating, n = ix.day[i], ix.rating[i], len(past)
    out = {"biz_prior_log": np.log1p(n)}
    if not n:
        return out
    days, ratings = ix.day[past], ix.rating[past]
    ages = day - days
    avg = ratings.mean()
    last_30, last_90 = ages <= 30, ages <= 90
    recent = ix.recent(past, 20)
    first = ix.first_timer[recent]
    agree = np.abs(ix.rating[recent] - rating) <= 0.5
    out.update({
        "biz_days_since_first_log": np.log1p(ages[0]),
        "biz_days_since_prev_log": np.log1p(ages[-1]),
        "biz_avg_rating": avg,
        "biz_rating_std": ratings.std(),
        "biz_extreme_share": np.isin(ratings, (1.0, 5.0)).mean(),
        "biz_own_minus_avg": rating - avg,
        "biz_own_dev": abs(rating - avg),
        "biz_last_30d_log": np.log1p(last_30.sum()),
        "biz_last_90d_log": np.log1p(last_90.sum()),
        "biz_burst": min(last_30.sum() / 30 / (n / max(ages[0], 30)), 10.0),
        "biz_shift_30d": ratings[last_30].mean() - avg if last_30.any() else np.nan,
        "biz_shift_90d": ratings[last_90].mean() - avg if last_90.any() else np.nan,
        "biz_recent_first_timer_share": first.mean(),
        "biz_recent_agreeing_first_timers": (first & agree).mean(),
    })
    return out


def build(data, ids) -> pd.DataFrame:
    """One row of signals per review id, indexed by review id."""
    ix = _index(data)
    positions = ix.ids.get_indexer(pd.Index(ids))
    if (positions < 0).any():
        raise KeyError("review id not in the index")
    rows, pairs = [], []
    for i in positions:
        by_biz = ix.past(ix.by_prod, ix.prod[i], ix.day[i])
        row = {**_own(ix, i), **_business(ix, i, by_biz)}
        by_user = None
        if ix.user[i] in ix.true_history:
            by_user = ix.past(ix.by_user, ix.user[i], ix.day[i])
            row.update(_reviewer(ix, i, by_user))
        rows.append(row)
        pairs.append((("rev_text", None if by_user is None else ix.recent(by_user, RECENT_OWN)),
                      ("biz_text", ix.recent(by_biz[ix.user[by_biz] != ix.user[i]], RECENT_BIZ))))

    # similarity: hashed word counts need no fitted vocabulary, so nothing can leak through one
    needed = [positions] + [other for pair in pairs for _, other in pair if other is not None]
    needed = np.unique(np.concatenate(needed))
    vectors = _HASH.transform(ix.text[needed])
    for row, i, pair in zip(rows, positions, pairs):
        mine = vectors[np.searchsorted(needed, i)]
        for name, other in pair:
            if other is not None and len(other):
                sims = (vectors[np.searchsorted(needed, other)] @ mine.T).toarray().ravel()
                row[f"{name}_max_sim"], row[f"{name}_mean_sim"] = sims.max(), sims.mean()
    return pd.DataFrame(rows, index=pd.Index(ids, name=data.index.index.name), columns=list(COLUMNS), dtype=float)


COLUMNS = (
    "own_rating", "own_extreme", "own_len_log", "own_words_log", "own_exclaim_rate", "own_caps_share",
    "own_digit_share", "own_word_len", "own_sentence_len", "own_first_person", "own_second_person",
    "own_weekend",
    "rev_prior_log", "rev_days_since_first_log", "rev_days_since_prev_log", "rev_tempo", "rev_min_gap_log",
    "rev_last_7d", "rev_last_30d", "rev_max_in_7d", "rev_max_per_day", "rev_multi_day_share",
    "rev_avg_rating", "rev_rating_std", "rev_extreme_share", "rev_same_rating_share", "rev_own_rating_dev",
    "rev_vs_biz_avg", "rev_vs_biz_abs", "rev_quiet_biz_share", "rev_text_max_sim", "rev_text_mean_sim",
    "biz_prior_log", "biz_days_since_first_log", "biz_days_since_prev_log", "biz_avg_rating",
    "biz_rating_std", "biz_extreme_share", "biz_own_minus_avg", "biz_own_dev", "biz_last_30d_log",
    "biz_last_90d_log", "biz_burst", "biz_shift_30d", "biz_shift_90d", "biz_recent_first_timer_share",
    "biz_recent_agreeing_first_timers", "biz_text_max_sim", "biz_text_mean_sim",
)


def family(column: str) -> str:
    """Which family a signal belongs to: rev_text_* counts as reviewer history."""
    return column.split("_")[0]
