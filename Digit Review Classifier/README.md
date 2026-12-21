# Digit Review Classifier

With only 45 reviews available for 450 handwritten digits, prioritizing the least confident predictions flagged 7 of 10 errors. Random selection would catch 1 on average.

![Errors sent for review as the review budget increases](results/review.svg)

## Decision

Imagine an operator checking scanned forms with time to review only 10% of the digits. Which predictions should go first? This experiment compares two queues with the same capacity.

| Policy | Images reviewed | Errors sent to review | Errors left unchecked |
| --- | ---: | ---: | ---: |
| No review | 0 | 0 | 10 |
| Uniform random sample, expected | 45 | 1 | 9 |
| Lowest confidence first | 45 | 7 | 3 |

The queue caught 70% of the errors. It also contained 38 correct predictions, so a reviewer would still spend most of their time confirming correct digits. The other 405 predictions had 99.26% accuracy. No human corrections were simulated.

## Method

1. Load the [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), containing 1,797 labeled 8×8 images. No external download is required.
2. Split by digit class with a fixed random seed of 42. Fit the scaler and logistic regression on 1,347 training images only. Accuracy on the 450 held-out images was 97.78%.
3. Rank predictions by the largest predicted class probability, smallest first. Break ties by test position. Select 45 images before inspecting their labels.
4. Compare against the exact random expectation. Each error has a 45/450 chance of selection, so the expected count is 10 × 45/450 = 1.

## Reproduce

Use Python 3.12 in a fresh virtual environment. Run these commands from the project folder.

```bash
python -m pip install -r requirements.txt
python review.py
python -m unittest -v
```

[Summary](results/summary.json) · [Ranked predictions](results/predictions.csv) · [Budget curve](results/curve.csv) · [Source](review.py)

To audit the result, filter the predictions file to rows where actual and prediction differ. Seven of these ten rows have review set to 1. The dataset index lets you retrieve each original image.

## Limits and next experiment

This is a retrospective single-split benchmark with only ten errors. Its ranking scores are uncalibrated. Three errors escaped the queue, and real forms may contain handwriting or scanning artifacts absent from this dataset. Before deployment, evaluate on unseen writers and scanners, then compare review time and missed errors across multiple batches.
