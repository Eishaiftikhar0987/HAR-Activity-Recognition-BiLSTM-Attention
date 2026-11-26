# Human Activity Recognition Using a Manually Implemented BiLSTM with Temporal Attention

*Building a deep learning model to recognize human activities from smartphone sensor data using a manually implemented Bidirectional LSTM and attention mechanism.*

## Introduction

Human Activity Recognition (HAR) is an interesting application of machine learning that allows computers to identify human activities using sensor data. It has applications in healthcare monitoring, fitness tracking, smart devices, and context-aware systems.

In this Applied Machine Learning project, I worked on recognizing human activities using smartphone accelerometer and gyroscope signals. The goal was not only to train a deep learning model but also to understand the internal working of recurrent neural networks by implementing the architecture manually using PyTorch tensor operations.

The project focuses on sequence learning, temporal pattern recognition, Bidirectional LSTM, and attention mechanisms.

## Dataset

The project uses the **UCI Human Activity Recognition Using Smartphones dataset**. It contains inertial sensor data collected from smartphones worn by participants while performing different physical activities.

The dataset includes accelerometer and gyroscope measurements representing body movement over time.

The model recognizes six activities:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

The sensor signals were segmented into windows of 128 time steps. At a sampling rate of 50 Hz, each window represents approximately 2.56 seconds of activity.

## Data Preprocessing

Before training, the dataset was prepared for sequence-based learning. Sensor data was organized into fixed-length windows and standardized to make the features more suitable for training.

Subject-based validation was used instead of randomly splitting windows. This approach helps avoid information leakage from the same subject appearing in both training and validation sets and provides a more meaningful evaluation of generalization.

## Model Architecture

The model was designed using the following architecture:

**Input Sensor Sequence → Bidirectional LSTM → Temporal Attention → Fully Connected Layer → Activity Prediction**

Instead of using PyTorch's built-in recurrent layers, the recurrent components were manually implemented using tensor operations.

The implementation included:

- RNN Cell
- LSTM Cell
- Sequence LSTM Layer
- Bidirectional LSTM
- Temporal Attention Mechanism

The final model uses a Bidirectional LSTM to learn temporal patterns from both directions of the input sequence.

### Why Bidirectional LSTM?

A standard recurrent network processes information from past to future. A Bidirectional LSTM processes a sequence in both forward and backward directions.

This allows the model to capture information from both sides of a time window. For human activity recognition, surrounding movement patterns can help distinguish activities that may look similar at an individual time step.

## Temporal Attention Mechanism

One of the most interesting components of this project is the temporal attention mechanism.

An attention layer assigns different weights to different time steps in a sequence. Instead of treating every sensor reading as equally important, the model learns which temporal regions contribute more strongly to its prediction.

For a window containing 128 time steps, uniform attention would assign a weight of:

\[
\frac{1}{128} \approx 0.0078125
\]

Attention visualization helps us examine how the trained model distributes importance across a time window.

## Training Configuration

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Maximum Epochs | 30 |
| Loss Function | Cross-Entropy |
| Gradient Clipping | 1.0 |

The best model checkpoint was selected using validation loss.

The best validation checkpoint was achieved at Epoch 3, with a validation loss of 0.10986 and validation accuracy of 96.78%.

## Model Performance

The trained model achieved:

**Test Accuracy: 89.41%**

The difference between validation and test performance highlights the importance of evaluating models on unseen data rather than relying only on training or validation metrics.

Some activities are easier to distinguish than others. Dynamic activities contain distinct movement patterns, while static activities such as sitting and standing may produce more similar sensor signals.

## Understanding the Attention Visualizations

The attention mechanism was analyzed using correctly classified test samples. For each selected activity, the body acceleration signals and temporal attention weights were visualized together.

These plots provide an opportunity to observe the movement signals alongside the attention distribution learned by the model.

### Walking

Walking contains repeated movement patterns across the sequence. The attention visualization shows concentrated peaks at particular temporal regions, indicating that the model assigns higher importance to selected portions of the signal.

![Walking Activity and Temporal Attention](results/task5/WALKING.png)

### Walking Upstairs

Walking upstairs contains movement patterns associated with ascending steps. The attention weights show a prominent peak within the window, suggesting that particular temporal regions receive substantially more attention than others.

![Walking Upstairs Activity and Temporal Attention](results/task5/WALKING_UPSTAIRS.png)

### Walking Downstairs

Walking downstairs produces dynamic acceleration patterns. The visualization shows multiple attention peaks across the sequence, indicating that the model assigns importance to more than one temporal region.

![Walking Downstairs Activity and Temporal Attention](results/task5/WALKING_DOWNSTAIRS.png)

### Sitting

Sitting is a relatively static activity. Its attention curve is more distributed across the sequence, with a gradual increase and decrease rather than the sharp peaks observed in some dynamic activities.

![Sitting Activity and Temporal Attention](results/task5/SITTING.png)

### Standing

Standing also produces relatively limited movement. The visualization shows a localized increase in attention, although the overall attention distribution is less sharply concentrated than some of the dynamic activity examples.

![Standing Activity and Temporal Attention](results/task5/STANDING.png)

### Laying

Laying produces a relatively stable body position. Its attention distribution is comparatively smooth across much of the window, which is consistent with the relatively stable nature of the activity.

![Laying Activity and Temporal Attention](results/task5/LAYING.png)

## Average Attention Across Activities

To examine the model's attention behavior beyond individual examples, attention weights were averaged across test windows for each activity.

All six activity curves were plotted together, along with a reference line representing uniform attention.

![Average Attention Across Activities](results/task5/task5_2_average_attention.png)

The averaged attention patterns show differences between dynamic and static activities. Dynamic activities tend to show more variation across temporal positions, while static activities have comparatively smoother distributions.

This analysis helps visualize how the model's learned temporal attention differs depending on the activity being recognized.

## Mean Maximum Attention Analysis

The mean maximum attention value was calculated by finding the maximum attention weight within each test window and averaging these values for each activity.

| Activity | Mean Maximum Attention |
|---|---:|
| Walking | 0.186818 |
| Walking Upstairs | 0.133373 |
| Walking Downstairs | 0.201067 |
| Sitting | 0.016907 |
| Standing | 0.015503 |
| Laying | 0.010461 |

The uniform attention reference is approximately 0.0078125.

The results show that walking downstairs and walking have the highest mean maximum attention values among the six activities. Static activities have substantially lower maximum attention values.

This suggests that the model concentrates more strongly on particular time steps for some dynamic activities, whereas attention is comparatively distributed across time for static activities.

## Challenges and Observations

One of the main challenges was distinguishing activities with similar sensor patterns, particularly sitting and standing.

The project also highlighted the importance of:

- Correctly preparing time-series data
- Avoiding data leakage
- Selecting checkpoints using validation performance
- Understanding the behavior of recurrent networks
- Analyzing predictions rather than relying only on accuracy
- Interpreting attention weights carefully

Attention visualization was particularly useful because it provided an additional way to inspect the model's behavior beyond the final predicted class.

## What I Learned

Through this project, I gained practical experience with:

- Human Activity Recognition using smartphone sensors
- Time-series data preprocessing
- Recurrent neural network fundamentals
- LSTM gates and memory
- Bidirectional sequence processing
- Temporal attention mechanisms
- Model training and validation
- Confusion matrix and performance analysis
- Attention visualization and interpretation
- Implementing deep learning components using PyTorch tensor operations

The most valuable part was manually implementing the recurrent components. It helped me move beyond simply using a deep learning library and understand more clearly how information flows through a sequence model.

## Conclusion

Human Activity Recognition demonstrates how deep learning can extract meaningful patterns from smartphone sensor data.

By implementing a Bidirectional LSTM with temporal attention manually, this project explored both the practical application of activity classification and the underlying mechanics of sequence learning.

The model achieved **89.41% test accuracy** across six activities. The attention analysis further provided insight into how different activities produce different temporal attention patterns.

This project was a valuable learning experience in understanding deep learning, sequence modeling, and the importance of analyzing a model's behavior—not just its final accuracy.

