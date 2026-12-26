# Trained review model: development results

All numbers are from reviews dated up to 2013, scored forward in time (train before the year, score the year;
reviewers in the scored rows are removed from training). Nothing dated 2014 or later was scored.
The target is Yelp's `filtered` flag, which is not proof of fraud.

## Design
Small boosted trees (LightGBM) on two things: a text score (`trust_model/text.py`: words, characters,
writing style, star rating) and 17 signals from the reviewer's earlier reviews (`trust_model/features.py`).
The text score of a training row comes from a text model that never saw that reviewer.

## Ranking quality
| | 2012 (807, 13.9% filtered) | 2013 (1,140, 16.1%) | pooled AUROC / AP |
|---|---|---|---|
| **Chosen: reviewer signals + text** | AUROC .820, AP .359 | .786, .359 | .800 / .360 |
| Text score alone | .747, .305 | .730, .317 | .739 / .311 |

Paired bootstrap by reviewer (1,000 resamples), chosen design minus:
text alone, AUROC +.061 [.041, .084], AP +.050 [.026, .069].

On the reviewers whose history is certainly complete (under 40 rows in the index), pooled AUROC is .784.

## What each family adds
| Family | Pooled AUROC effect | Kept |
|---|---|---|
| Text score | +.023 [.009, .036] on top of all signals | yes |
| Reviewer history | +.067 [.046, .090] over review-only signals + text | yes |
| Review's own style and rating, again as tree inputs | +.004 [-.004, .012] | no: the text score has them |
| Business history | +.002 [-.004, .008] | no: see below |

The text and style rows were measured with the other families present.

**Model choice**, measured with review-only and reviewer signals together: logistic regression pooled AUROC
.793, LightGBM .803 (+.011 [.001, .022], AP +.016 [-.006, .040]), a blend of the two .802. LightGBM alone.
Few settings were tried (one per learner). Choices were made on these same folds, so expect a little less later.

## Limits of the data
- **Business history is dropped.** The index keeps each business's 60 most recent rows whatever their date,
  so the number of earlier rows depends on how many came later: information from the future. 92% of the
  development sample reviews are at such businesses, and merely knowing which is which gives AUROC .46.
- **Reviewers have a similar cap (40).** 7.7% of development sample reviews are by reviewers at it, and none of
  them was filtered. Blanking their history would reveal that (AUROC .455 from the blank alone), so it is
  left as the index has it: their earlier count can read too low, which does not help the score.
  A live system with full history would not have this distortion.
- Reviewers outside the sample have cut-off history, so their reviewer signals are blank and the score rests
  almost entirely on the text.

## Cutoff
Flag when the score is at least the cutoff. `TrustModel.fit` takes the most recall for which
accuracy, computed at a **14% filtered share**, is still at least **85.5%**, from scores on training rows by trees
that did not train on that reviewer. Using a fixed share keeps the cutoff from moving with the training mix;
14% and the extra half point are margin, because flagging nothing already scores 1 - share.

Cutoff chosen this way inside each fold's training rows:

| Scored year | cutoff | recall | accuracy | accuracy at 12% / 13% / 14% share |
|---|---|---|---|---|
| 2012 | .383 | .250 | .849 | .862 / .855 / .848 |
| 2013 | .397 | .168 | .832 | .864 / .856 / .849 |

Chosen on the 2012 scores and applied to 2013 (cutoff .446): recall .130, precision .48, accuracy .837,
queue 4.4% of reviews. On 2012 itself that cutoff gives only .054 recall, so a single year is a shaky base.

**The goal (20% recall at 85% accuracy) is not secured.** In 2013 the filtered share was 16.1%, so flagging
nothing scored 83.9% and no cutoff tried reached both. At a 12-13% share the folds suggest recall around 17-25% with
accuracy 85.5-86.4%. A lower cutoff buys recall and costs accuracy:
.34 gives recall .32 / .36 (2012 / 2013) with accuracy at a 14% share of .844 / .806.
The cutoff rule was picked after seeing these folds.
