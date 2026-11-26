# Task 2 — Recurrent layers implemented from equations

The hidden size is **64** and the input has **9 channels**. All custom-cell weights and biases are initialised uniformly in \([-1/\sqrt{64},+1/\sqrt{64}]
\). The classifier is initialised in the same range. Initial hidden and cell states are zero.

## RNN cell

\[
h_t=\tanh(Wx_t+Uh_{t-1}+b)
\]

The RNN cell is implemented as a reference layer for the assignment's comparison; it is not used by HARNet.

## LSTM cell

The single stacked projection is split in the order input, forget, candidate, output:

\[
i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i),\quad
f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)
\]
\[
g_t=\tanh(W_g x_t+U_g h_{t-1}+b_g),\quad
o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)
\]
\[
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\quad
h_t=o_t\odot\tanh(c_t)
\]

The `LSTM` layer iterates through all 128 time steps and returns `(B,128,64)`.

## Bidirectional LSTM

Two independent LSTM layers read the sequence in forward and reverse order. The backward output sequence is flipped back to align time positions, then concatenated with the forward outputs. Shape: `(B,128,128)`.

## Temporal attention

\[
e_t=v^T\tanh(W_a h_t+b_a),\quad
\alpha_t=\frac{\exp(e_t)}{\sum_s\exp(e_s)},\quad
c=\sum_t\alpha_t h_t
\]

Attention returns the weighted context vector `(B,128)` and weights `(B,128)`. The network sends the context vector to a six-logit linear classifier.

See `src/layers.py` and `src/model.py`; shape, parameter count, positivity, and attention-sum checks run with `python src/model.py`.
