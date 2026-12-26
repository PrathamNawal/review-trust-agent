import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trust_model.metrics import cutoff_for_accuracy, paired_bootstrap, summary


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


if __name__ == "__main__":
    unittest.main()
