# Task 6 — Analysis

## 6.1 Subject-Based Validation

We used subject-based validation instead of randomly splitting windows because windows from the same person can have similar movement patterns. Random splitting may place data from the same subject in both training and validation sets, causing data leakage. Subject-based validation provides a better evaluation of how well the model generalizes to unseen individuals.

## 6.2 Most Confused Activities

SITTING and STANDING are among the most difficult activities to distinguish because both involve relatively little movement and similar body positions. Their sensor signals can be similar, making classification challenging for the model.

## 6.3 LAYING Recognition

LAYING is relatively easy to recognize because the body remains in a stable horizontal position with very limited movement. The accelerometer captures gravity orientation, which provides useful information for identifying this activity.

## 6.4 Attention Patterns

Moving activities generally show more concentrated attention compared to static activities. During walking, the model can focus on important time steps containing movement patterns. Static activities produce more consistent signals, so attention is comparatively less concentrated.

## 6.5 Bidirectional LSTM

A Bidirectional LSTM processes a sequence in both forward and backward directions. This allows it to use past and future context when classifying a complete time window. Backward processing is unsuitable for real-time prediction when future data is unavailable, such as online forecasting or live monitoring that must make predictions immediately.

## 6.6 LSTM and Gradient Clipping

LSTM uses memory cells and gates to control the flow of information, helping preserve important information over longer sequences and reducing the vanishing gradient problem compared with a plain RNN. Gradient clipping limits excessively large gradients during training, helping prevent exploding gradients and improving training stability.