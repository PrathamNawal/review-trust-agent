import numpy as np
import pandas as pd

from trust_model.data import Data
from trust_model.text import TextScorer, style


def toy():
    bad = "BEST PLACE EVER!!! Amazing amazing, you must go!"
    good = "I had the $12 ramen on a Tuesday; the broth was rich but my noodles were soft."
    rows = [(i, i, 5.0 if i % 2 else 3.0, pd.Timestamp("2010-01-01"), bad if i % 2 else good, bool(i % 2))
            for i in range(40)]
    index = pd.DataFrame(rows, columns=["user_id", "prod_id", "rating", "date", "review_text", "filtered"])
    return Data(index, index.index)


def test_learns_and_is_deterministic():
    data = toy()
    ids = data.index.index
    first = TextScorer().fit(data, ids).score(data, ids)
    second = TextScorer().fit(data, ids).score(data, ids)
    assert np.array_equal(first, second)
    assert ((first >= 0) & (first <= 1)).all()
    assert first[1::2].min() > first[0::2].max()


def test_scores_do_not_depend_on_labels_or_ids_of_scored_rows():
    data = toy()
    scorer = TextScorer().fit(data, data.index.index[:30])
    held = data.index.index[30:]
    before = scorer.score(data, held)
    data.index.loc[held, ["filtered", "user_id", "prod_id"]] = [True, 0, 0]
    assert np.array_equal(before, scorer.score(data, held))


def test_empty_text_is_scored():
    data = toy()
    scorer = TextScorer().fit(data, data.index.index)
    data.index.loc[0, "review_text"] = None
    assert np.isfinite(scorer.score(data, [0])).all()
    assert np.isfinite(style("", 1.0)).all()
