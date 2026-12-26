import time

import numpy as np
import pandas as pd
import pytest

from trust_model import features
from trust_model.data import Data


@pytest.fixture(scope="module")
def data():
    return Data.load()


def _focal(data):
    """A development review with both reviewer and business history."""
    sample = data.sample[data.sample["date"] <= "2013-06-30"]
    table = features.build(data, sample.index[:400])
    return table.index[(table["rev_prior_log"] > 1) & (table["biz_prior_log"] > 2)][0]


def test_label_and_later_rows_cannot_change_the_signals(data):
    focal = _focal(data)
    before = features.build(data, [focal])
    row = data.index.loc[focal]
    related = (data.index["user_id"] == row["user_id"]) | (data.index["prod_id"] == row["prod_id"])
    later = (data.index["date"] >= row["date"]) & (data.index.index != focal)
    assert (related & later).any()

    changed = data.index.copy()
    changed["filtered"] = ~changed["filtered"]
    changed.loc[later, "rating"] = 6 - changed.loc[later, "rating"]
    changed.loc[later, "review_text"] = row["review_text"]
    changed.loc[later, ["user_id", "prod_id"]] = [row["user_id"], row["prod_id"]]
    after = features.build(Data(changed, data.sample_ids), [focal])
    pd.testing.assert_frame_equal(before, after)


def test_row_order_cannot_change_the_signals(data):
    focal = _focal(data)
    shuffled = Data(data.index.sample(frac=1, random_state=0), data.sample_ids)
    pd.testing.assert_frame_equal(features.build(data, [focal]), features.build(shuffled, [focal]))


def test_cut_off_reviewers_get_no_history_and_one_review_is_quick(data):
    outsider = data.index.index[~data.index["user_id"].isin(data.sample["user_id"])][0]
    row = features.build(data, [outsider]).iloc[0]
    assert np.isnan(row[[c for c in features.COLUMNS if c.startswith("rev_")]]).all()
    start = time.perf_counter()
    features.build(data, [_focal(data)])
    assert time.perf_counter() - start < 5  # includes picking the review; one build is far under 1 s
