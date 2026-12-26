import time

import numpy as np
import pandas as pd
import pytest

from trust_model import features
from trust_model.data import Data
from trust_model.model import pick_cutoff


@pytest.fixture(scope="module")
def data():
    return Data.load()


def _focal(data):
    """A development review whose reviewer has history."""
    sample = data.sample[data.sample["date"] <= "2013-06-30"]
    table = features.build(data, sample.index[:400])
    return table.index[table["rev_prior_log"] > 1][0]


def test_label_and_later_rows_cannot_change_the_signals(data):
    focal = _focal(data)
    before = features.build(data, [focal])
    row = data.index.loc[focal]
    related = data.index["user_id"] == row["user_id"]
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


def test_cutoff_takes_the_most_recall_the_accuracy_floor_allows():
    labels, scores = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0], [.9, .8, .7, .6, .5, .4, .3, .2, .1, .0]
    # at a 14% share: flagging to 0.7 gives 0.14 * 1 + 0.86 * 7/8 = 0.8925, to 0.6 gives 0.785
    assert pick_cutoff(labels, scores, share=0.14, floor=0.855) == 0.7
    assert pick_cutoff(labels, scores, share=0.14, floor=0.99) > 0.9
