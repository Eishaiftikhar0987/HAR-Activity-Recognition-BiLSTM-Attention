# Tasks 1–4 summary

## Data

Raw train windows: 7,352; raw test windows: 2,947. Subject-wise validation volunteers: 3, 15, 25, and 30. After splitting: 5,891 train and 1,461 validation windows. The test subjects remain separate.

## Network

Manual RNN cell, LSTM cell/layer, bidirectional LSTM, and temporal attention are implemented. HARNet has 46,982 trainable parameters.

## Training

30 epochs completed. Lowest validation loss occurred at epoch 3 (validation loss 0.10986, validation accuracy 96.78%).

## Test

Test accuracy: **89.41%**. Sitting and standing are the most confused pair in this run. Per-class accuracy and the full confusion matrix are in `table4_test_results.md`.
