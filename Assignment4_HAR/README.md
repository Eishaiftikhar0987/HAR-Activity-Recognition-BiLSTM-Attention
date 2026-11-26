# Recognizing Human Activity from Phone Motion Sensors

**Applied Machine Learning — Assignment 4**  
Human Activity Recognition using the UCI Smartphone dataset and recurrent layers implemented manually in PyTorch.

> This repository covers Tasks 1–4. Task 5 (attention visualisation), Task 6 (analysis), and Task 7 (front end / blog / LinkedIn) are not included yet.

## 1. Project overview

A smartphone worn at the waist records 9 inertial channels at 50 Hz. Every sample is a 128-step (2.56-second) window. The model predicts one of six activities: walking, walking upstairs, walking downstairs, sitting, standing, or laying.

The recurrent cells and layers are implemented using PyTorch tensor operations and autograd. The code does **not** use `nn.RNN`, `nn.LSTM`, `nn.GRU`, their cell variants, `nn.MultiheadAttention`, scikit-learn, Keras, or TensorFlow.

## 2. Dataset

Use the UCI Human Activity Recognition Using Smartphones dataset. Extract the downloaded outer ZIP and its nested `UCI HAR Dataset.zip` into `data/`. The raw dataset is excluded from this project ZIP and Git repository.

Required layout after extraction:

```text
data/UCI HAR Dataset/
  activity_labels.txt
  train/Inertial Signals/ ...
  train/y_train.txt
  train/subject_train.txt
  test/Inertial Signals/ ...
  test/y_test.txt
  test/subject_test.txt
```

Download page: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## 3. Environment

```bash
pip install -r requirements.txt
```

## 4. Run tasks

From the repository root:

```bash
python src/prepare.py
python src/plot_windows.py
python src/model.py
python src/train.py
python src/test_model.py
```

- `prepare.py`: reads the raw signals, checks the official class counts, converts labels 1–6 to 0–5, makes the specified subject-wise validation split, standardises channels using training windows only, creates tensors, and writes the data summary.
- `plot_windows.py`: plots one example window for each activity (body acceleration and gyroscope).
- `model.py`: runs cell/layer/network shape checks and the hand parameter-count calculation.
- `train.py`: trains for 30 epochs using batch size 64, Adam (learning rate 0.001), cross-entropy, gradient norm clipping 1.0, and stores the model with the lowest validation loss. All recurrent cells and layers are implemented manually using PyTorch tensor operations; no built-in recurrent or attention modules are used.
- `test_model.py`: loads the selected checkpoint and evaluates the test set, calculating accuracy, confusion matrix, and per-class accuracy using the functions in `metrics.py`.

## 5. Task 1 — Data preparation

- Raw training shape: `(7352, 128, 9)`; raw test shape: `(2947, 128, 9)`.
- Validation volunteers: `[3, 15, 25, 30]` (selected only from the original training split).
- Labels are converted from `1–6` to `0–5`.
- Standardisation is per sensor channel; mean and standard deviation are computed from training windows only, across windows and time steps, then applied unchanged to validation and test.
- Signals become `torch.float32` with shape `(N, 128, 9)`; labels become `torch.long`.

See `results/table1_data.md` and `results/example_windows.png`.

## 6. Task 2 — Manual network

Architecture: manually implemented BiLSTM (64 hidden units in each direction) → additive temporal attention (64 units) → `nn.Linear(128, 6)`.

The manually implemented layers in `src/layers.py` include a plain RNN cell, LSTM cell, sequence LSTM layer, bidirectional LSTM, and attention pooling. The final network uses the BiLSTM and attention.

Trainable parameters (hand calculation and model check): **46,982**.

## 7. Task 3 — Training

Settings: 30 epochs, batch size 64, Adam learning rate `1e-3`, cross-entropy loss, gradient clipping at total norm `1.0`, and shuffle each epoch. Training/validation loss and validation accuracy are plotted. The best validation-loss checkpoint is saved as `results/har_best.pt`.

See `results/table2_network_training.md`, `results/history.json`, and plots.

## 8. Task 4 — Test evaluation

The selected checkpoint is evaluated on the test split. `src/metrics.py` implements accuracy, the confusion matrix, and per-class accuracy directly, without scikit-learn. Results are saved in `results/test_results.json`, `results/table4_test_results.md`, and `results/confusion_matrix.png`.

## Repository tree

```text
src/       loaders, preparation, manual layers, model, training, metrics, test script
results/   tables, plots, logs, model checkpoint
 data/     dataset location (raw data excluded)
README.md
requirements.txt
```

## Run summary from this completed version

- Best validation-loss epoch: **3** (validation loss `0.10986`, validation accuracy `96.78%`).
- Test accuracy: **89.41%**. The main confusion is sitting vs standing.
- The assignment's reference is approximately 90–93%, so this run is slightly below that reference range but above its stated 80% bug-check threshold. The test set was evaluated once and was not used to tune the model.

The assignment warns against AI-generated direct copy/paste submissions; use this as a study/reference project and make sure you can explain every component in the viva.

## Verification and implementation note

- `results/split_correctness_check.txt` checks the subject split, window totals, and the means/stds of the **standardized training tensors** (all channels are approximately mean 0 and std 1).
- `src/train.py` now uses the manually implemented recurrent layers in eager PyTorch (no `torch.jit` and no built-in recurrent/attention modules). Eager CPU training is substantially slower. The saved training history/checkpoint in this package was produced earlier using TorchScript compilation of the same handwritten layers to accelerate the loops; TorchScript did not substitute a built-in RNN/LSTM/attention module. The checkpoint was then re-evaluated with the eager model in `src/test_model.py`, reproducing the reported 89.41% test accuracy.
## Task 5: Attention Analysis

Task 5 was completed using the trained BiLSTM Attention model.

- **Task 5.1:** Individual attention visualizations were generated for six activities using correctly classified test samples.
- **Task 5.2:** Average attention curves were plotted for all six activities.
- **Task 5.3:** Mean maximum attention values were calculated for each activity.

Results are saved in `results/task5/`.

## Task 6: Analysis

The conceptual analysis of subject-based validation, activity confusion, LAYING recognition, attention behavior, bidirectional LSTM, and gradient clipping is available in `results/analysis.md`.