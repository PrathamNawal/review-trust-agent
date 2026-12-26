# Trained review model: final result

**The goal (20% of filtered reviews found at 85% accuracy or better) was not met.** The model ranks reviews
better than the earlier trained models, but at the cutoff fixed in advance it finds few of them.

Numbers come from `experiments/trained-model-final.json`, produced once on a free GitHub runner
(`.github/workflows/final-eval.yml`). "Found" means recall of reviews Yelp filtered. 95% intervals in brackets.

**A: 1,489 sample reviews from 2014 on (12.0% filtered; flagging nothing scores 88.0% accuracy)**

| Model | Found | Precision | Accuracy | Flagged | Ranking score (AUROC) |
|---|---|---|---|---|---|
| New model | 8.4% [4.5, 12.4] | 44% | 87.8% | 2.3% | 0.788 |
| 39-feature logistic | 5.1% [2.1, 8.4] | 50% | 88.0% | 1.2% | 0.753 |
| 17-feature logistic | 3.9% [1.2, 6.8] | 39% | 87.8% | 1.2% | 0.714 |

New model minus the 39-feature one: ranking +0.035 [+0.016, +0.054] (real); found +3.4 points [-1.2, +8.1] (could be luck).

**B: 4,631 later reviews no model had scored (5.5% filtered)**: ranking +0.038 [+0.003, +0.075], found +4.3 points [+0.9, +8.3]
against the 39-feature model. B's reviewers are a subset of A's and are unusually prolific, so it is not independent evidence.

**Why so few are flagged.** The cutoff was chosen on 2012-2013 to keep accuracy at 85% with a margin. On 2014 it
landed at 87.8%, so it was stricter than needed. It has not been moved after seeing the result: that would be fitting to the test.
On the development years the same model found 25% at 84.9% (2012) and 17% at 83.2% (2013), which also misses the line.

**Limits**
- `filtered` is Yelp's own filter outcome, not proven fraud.
- A had been scored by two earlier experiments.
- The data keeps only each business's most recent reviews, which leaks later information; the new model drops business
  signals for that reason, the baselines still use them.
- The app ships `trust_model/model.pkl` (built with Python 3.12 and the pinned libraries). With other versions it
  refits on first use, which took about 13 minutes on a busy 4-core machine.
- The earlier Jev runs were on different review samples, so they are not compared here.
