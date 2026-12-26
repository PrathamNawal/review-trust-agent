import json
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trust_model import final_eval
from trust_model.baseline import Baseline, build_features
from trust_model.data import DEV_END, Data
from trust_model.metrics import cutoff_for_accuracy, paired_bootstrap, summary
from trust_model.model import pick_cutoff


class MetricTests(unittest.TestCase):
    def test_summary_counts_and_flag_nothing(self):
        s = summary([1, 1, 0, 0], [.9, .2, .8, .1], .5)
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"], s["queue_share"]), (1, 1, 1, 1, .5))
        none = summary([1, 0, 0, 0], [.9, .2, .3, .1], None)
        self.assertEqual((none["recall"], none["precision"], none["accuracy"]), (0, None, .75))

    def test_cutoff_takes_most_recall_and_never_splits_a_tie(self):
        y, score = [1, 0, 1, 0, 0, 0], [.9, .5, .5, .1, .1, .1]
        self.assertEqual(cutoff_for_accuracy(y, score, .8), .5)
        self.assertEqual(cutoff_for_accuracy(y, score, .83), .5)  # 5/6 correct
        self.assertEqual(cutoff_for_accuracy([1, 0, 0, 0], [0, 1, 1, 1], .75) > 1, True)  # flag nothing
        self.assertIsNone(cutoff_for_accuracy(y, score, .9))

    def test_paired_bootstrap(self):
        y = np.tile([1, 0, 0, 0], 50)
        noise = np.random.default_rng(1).random(200)
        diff, low, high = paired_bootstrap(y, y + noise * .1, noise, np.arange(200) // 2, roc_auc_score, n=200)
        self.assertTrue(0 < low <= diff <= high)
        self.assertEqual(paired_bootstrap(y, noise, noise, np.arange(200), roc_auc_score, n=50), (0, 0, 0))


def made_up(n=240):
    """Reviews 2010-2014: odd reviewers are filtered and write differently."""
    rng = np.random.default_rng(0)
    user = np.arange(n) // 2
    bad = user % 2 == 1
    index = pd.DataFrame({
        "user_id": user, "prod_id": rng.integers(0, 6, n), "rating": rng.integers(1, 6, n).astype(float),
        "date": pd.to_datetime([f"{2010 + (i // 2) % 5}-{1 + i % 12:02d}-15" for i in range(n)]),
        "review_text": [("amazing best ever!" if b else "the soup was fine today.") + f" visit {i % 7}"
                        for i, b in enumerate(bad)],
        "filtered": bad})
    # every tenth reviewer has a second row that is outside the sample (feeds split B)
    return Data(index, [i for i in range(n) if not (i % 2 == 1 and (i // 2) % 10 == 4)])


class BaselineTests(unittest.TestCase):
    def test_features_and_fit_ignore_labels_and_later_rows(self):
        data = made_up()
        split = data.folds()[0]
        later = data.index.copy()
        after = later["date"] > pd.Timestamp("2012-12-31")
        later.loc[after, ["rating", "review_text", "filtered"]] = [1.0, "changed words entirely", True]
        untouched = split.test  # dated 2012
        with tempfile.TemporaryDirectory() as cache:
            cache = Path(cache)
            a, b = (build_features(d, untouched, cache) for d in (data, Data(later, data.sample_ids)))
            pd.testing.assert_frame_equal(a, b)
            for name, width in (("baseline17", 17), ("baseline39", 39)):
                one, two = (Baseline(name, cache).fit(d, split) for d in (data, Data(later, data.sample_ids)))
                self.assertEqual(one.model[0].n_features_in_, width)
                np.testing.assert_allclose(one.score(data, untouched), two.score(data, untouched))
                self.assertGreater(roc_auc_score(data.labels(untouched), one.score(data, untouched)), .9)


class Stub:
    """Scores by exclamation mark; fails if it is ever shown a 2014 label."""
    cutoff = .5

    def fit(self, data, split):
        assert not data.index.loc[data.index["date"] > DEV_END, "filtered"].any()
        return self

    def score(self, data, ids):
        return data.index.loc[ids, "review_text"].str.contains("!").to_numpy(dtype=float)


class Ranked:
    def fit(self, data, split):
        return self

    def score(self, data, ids):
        return np.random.default_rng(2).random(len(ids)) + data.labels(ids).to_numpy()


class FinalEvalTests(unittest.TestCase):
    def test_baseline_cutoffs_follow_the_model_s_rule(self):
        data = made_up()
        scores = [Ranked().score(data, s.test) for s in data.folds()]
        labels = [data.labels(s.test) for s in data.folds()]
        self.assertEqual(final_eval.development_cutoff(Ranked, data),
                         pick_cutoff(np.concatenate(labels), np.concatenate(scores)))

    def test_scores_once_from_a_clean_tree_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cache = Path(tmp) / "repo", Path(tmp) / "cache"
            root.mkdir()

            def git(*args):
                subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                               check=True, capture_output=True)

            git("init", "-q")
            git("commit", "-q", "--allow-empty", "-m", "frozen")
            data = made_up()
            models = {"TrustModel": Stub, "baseline17": partial(Baseline, "baseline17", cache)}

            (root / "uncommitted.py").write_text("x")
            with self.assertRaisesRegex(SystemExit, "not clean"):
                final_eval.main(data, models, root, n=50)
            (root / "uncommitted.py").unlink()

            final_eval.main(data, models, root, n=50)
            report = json.loads((root / final_eval.REPORT).read_text())
            a, b = report["splits"].values()
            self.assertGreater(b["n"], 0)
            self.assertEqual(a["models"]["TrustModel"]["recall"], 1)
            self.assertIsNotNone(a["models"]["baseline17"]["cutoff"])
            self.assertEqual(len(a["paired"]["TrustModel minus baseline17"]["recall"]), 3)

            git("add", "-A")
            git("commit", "-q", "-m", "report")
            with self.assertRaisesRegex(SystemExit, "exists"):
                final_eval.main(data, models, root, n=50)


if __name__ == "__main__":
    unittest.main()
