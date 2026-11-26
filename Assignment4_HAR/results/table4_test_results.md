# Table 3 - Test Results

**Test accuracy:** 89.41%

## Per-class accuracy

| Activity | Correct / Total | Accuracy |
|---|---:|---:|
| WALKING | 451 / 496 | 90.93% |
| WALKING_UPSTAIRS | 468 / 471 | 99.36% |
| WALKING_DOWNSTAIRS | 399 / 420 | 95.00% |
| SITTING | 353 / 491 | 71.89% |
| STANDING | 448 / 532 | 84.21% |
| LAYING | 516 / 537 | 96.09% |

## Confusion matrix

Rows = true activity; columns = predicted activity.

| True \ Predicted | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---|---|---|---|---|---|
| WALKING | 451 | 17 | 28 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 1 | 468 | 2 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 0 | 21 | 399 | 0 | 0 | 0 |
| SITTING | 0 | 3 | 0 | 353 | 135 | 0 |
| STANDING | 3 | 0 | 0 | 81 | 448 | 0 |
| LAYING | 0 | 21 | 0 | 0 | 0 | 516 |
