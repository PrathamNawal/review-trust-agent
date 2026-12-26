"""Data and time splits for the trained review model. Every other module gets its rows from here.

The rule: a review is described and scored using only reviews dated before it, and everything that is
fitted is fitted on training rows only. `filtered` is Yelp's own filter outcome, not proven fraud.
"""

import gzip
import pickle
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEV_END = pd.Timestamp("2013-12-31")  # 2014 onwards is for the final evaluation only
FOLDS = (("2012", "2011-12-31", "2012-12-31"), ("2013", "2012-12-31", "2013-12-31"))


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.Index       # sample reviews with true reviewer history: use for reviewer features
    train_text: pd.Index  # every usable review: text, rating and business features only
    test: pd.Index


class Data:
    def __init__(self, index: pd.DataFrame, sample_ids):
        """`index`: all reviews by review_id. `sample_ids`: the reviews whose reviewer history is true."""
        self.index = index
        self.sample_ids = pd.Index(sample_ids)

    @classmethod
    def load(cls):
        with gzip.open(ROOT / "data" / "full_index.pkl.gz", "rb") as f:
            index = pickle.load(f)["df"].drop(columns=["label"])
        return cls(index, pd.read_csv(ROOT / "data" / "sample.csv", usecols=["review_id"])["review_id"])

    @cached_property
    def sample(self) -> pd.DataFrame:
        return self.index.loc[self.sample_ids]

    def labels(self, ids) -> pd.Series:
        return self.index.loc[ids, "filtered"].astype(int)

    def _split(self, name, train_end, test_ids) -> Split:
        """Reviewers in the test rows are taken out of the training rows, so none can be memorised."""
        test_users = self.index.loc[test_ids, "user_id"].unique()
        past = self.index[(self.index["date"] <= pd.Timestamp(train_end)) & ~self.index["user_id"].isin(test_users)]
        return Split(name, past.index[past.index.isin(self.sample_ids)], past.index, pd.Index(test_ids))

    def folds(self) -> list[Split]:
        """Forward-in-time development folds. Choose everything on these."""
        dates = self.sample["date"]
        return [self._split(name, train_end, dates.index[(dates > train_end) & (dates <= end)])
                for name, train_end, end in FOLDS]

    def final_splits(self) -> list[Split]:
        """Scored once, by final_eval.py, after the design is frozen."""
        recent = self.index[self.index["date"] > DEV_END]
        a = recent.index[recent.index.isin(self.sample_ids)]
        dev_users = self.sample.loc[self.sample["date"] <= DEV_END, "user_id"].unique()
        b = recent.index[~recent.index.isin(self.sample_ids) & recent["user_id"].isin(self.sample["user_id"])
                         & ~recent["user_id"].isin(dev_users)]
        return [self._split("A: 2014 sample, scored before", DEV_END, a),
                self._split("B: fresh 2014 reviews", DEV_END, b)]
