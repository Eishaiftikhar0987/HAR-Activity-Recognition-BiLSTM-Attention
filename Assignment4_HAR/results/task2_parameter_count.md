# Task 2.6 — Trainable parameter calculation

For hidden size \(H=64\), input size \(D=9\), and six output classes:

- One LSTM direction: \(4H(D+H)+4H = 4(64)(9+64)+4(64)=18,944\).
- Bidirectional LSTM: \(2(18,944)=37,888\).
- Attention: \(64(128)+64+64=8,320\).
- Output layer: \(128(6)+6=774\).

**Total = 37,888 + 8,320 + 774 = 46,982 trainable parameters.** The code checks this against the parameter count from the actual model.
