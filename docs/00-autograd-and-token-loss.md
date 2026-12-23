# 00 · Which predictions should change?

[All lessons](README.md) · [Previous · Introduction to RL](intro-to-rl.md) · [Setup](../README.md#quick-start)

Suppose we ask a model for 10 and it predicts 7. We can fix the prediction by increasing the weight or the bias. If we add 0.01 to each in turn, which change helps more?

## M0.1 · Trace a scalar backward

In [m0_1_autograd.py](../examples/m0_1_autograd.py), the input is 2, the weight is 3, the bias is 1 and the target is 10. The forward pass gives `z = wx = 6`, `y = z + b = 7` and squared error `L = (y − 10)² = 9`.

![Forward values from x and w through multiplication and addition to squared loss, with reverse gradients of minus six and minus twelve.](assets/autograd-graph.svg)

Start at the right. The derivative of the loss with respect to the prediction is `2(y − 10) = −6`. Addition has two local derivatives, `dy/dz = 1` and `dy/db = 1`. Each path carries −6. Since `dz/dw = x = 2`, the chain rule gives `dL/dw = −12` and `dL/db = −6`.

Try the two changes on paper. Increasing the bias by 0.01 changes the prediction to 7.01 and the loss to 8.9401. Increasing the weight by 0.01 changes the prediction to 7.02 and the loss to 8.8804. The loss drops by almost 0.06 and 0.12, just what the two derivatives predict for a small step. The factor of two came from the input.

`loss.backward()` accumulates these values in the leaf tensors' `.grad` fields. The intermediate tensors participate even though PyTorch normally does not retain their gradients. If a parameter contributes through two paths, the contributions add. In [test_autograd.py](../tests/test_autograd.py), also check how gradients from separate backward passes accumulate.

## M0.2 · Move the parameters

[m0_2_manual_sgd.py](../examples/m0_2_manual_sgd.py) uses stochastic gradient descent (SGD). Subtract a small multiple of each derivative. With learning rate 0.05 the first update gives `w = 3.6` and `b = 1.3`, so the next prediction is 8.5 and the loss falls to 2.25.

```python
with torch.no_grad():
    w -= lr * w.grad
    b -= lr * b.grad
```

The manual example then assigns `None` to both gradient fields. Otherwise the next backward would add a new derivative to the previous one. [m0_2_torch_sgd.py](../examples/m0_2_torch_sgd.py) separates clearing (`zero_grad`), differentiation (`backward`) and mutation (`step`). Later we will intentionally delay clearing to combine several backward passes.

A single point admits many lines. [m0_2_train_linear.py](../examples/m0_2_train_linear.py) fits five inputs to `2x + 1` using mean squared error in [linear.py](../src/mini_rl/linear.py). [test_linear.py](../tests/test_linear.py) checks the learned parameters and a prediction outside the training inputs.

## M0.3 · From a score to a token loss

Imagine a function that takes a list of integers and guesses the next one. A tokenizer turns text into those integers. Each ID stands for a piece of text, called a **token**. To generate a reply, draw an ID from the model’s probabilities, append it to the list and call the function again.

To train on an existing reply, we already know which ID came next. We can ask how surprised the model was by it. If the model assigned the right ID probability 0.9, its loss is `−ln(0.9) ≈ 0.105`. At 0.01 the loss is about 4.605. A very confident mistake costs much more.

A vocabulary of size V gives V scores, or **logits**, at every position. Softmax normalizes their exponentials into probabilities. For target class k, cross entropy against a one-hot label is the negative log likelihood (NLL) of k.

```text
p[j] = exp(s[j]) / sum_i exp(s[i])
L    = −log p[k] = log(sum_i exp(s[i])) − s[k]
dL/ds[j] = exp(s[j]) / sum_i exp(s[i]) − 1[j = k]
         = p[j] − one_hot(k)[j]
```

The first derivative term comes from the log of the sum. Only the target contributes to the second. With probabilities `[0.1, 0.2, 0.7]` and target 2, the loss is about 0.357 and the gradient is `[0.1, 0.2, −0.3]`. Descending raises the target logit.

### Shift both the target and its mask

A causal model can see the current input. Asking it to predict that same input would leak the answer. In [logprobs.py](../src/mini_rl/logprobs.py) the essential slices are

```python
shifted_logits = logits[:, :-1, :]
shifted_targets = input_ids[:, 1:]
```

For B sequences of length T, `[B,T−1,V]` scores predict `[B,T−1]` IDs. Log-softmax along V followed by gathering each known ID gives `[B,T−1]` chosen log probabilities. Position zero has no preceding logit. The last logit has no supplied next target.

![Prompt, sampled actions, tool context and padding aligned with the preceding logit index and the shifted binary action mask.](assets/shifted-token-mask.svg)

The figure previews a later tool turn. For the simpler [m0_3_logprobs.py](../examples/m0_3_logprobs.py) input `[0,1,2,0]`, next targets are `[1,2,0]` with probabilities `[0.6,0.7,0.8]`. The full response mask `[0,0,1,1]` becomes `[0,1,1]`. The mean loss is `−(log 0.7 + log 0.8)/2 ≈ 0.290`. The gradient above halves because two targets contribute.

The prompt conditions both predictions. Excluding a target from direct loss still allows its context to affect later gradients. Response-only supervised fine-tuning (SFT) often uses such a mask. Pretraining can score all eligible next tokens. [test_logprobs.py](../tests/test_logprobs.py) compares with cross entropy, checks masked gradients and rejects an empty selection.

## Run the three experiments

```bash
uv run python examples/m0_1_autograd.py
uv run python examples/m0_2_manual_sgd.py
uv run python examples/m0_2_torch_sgd.py
uv run python examples/m0_2_train_linear.py
uv run python examples/m0_3_logprobs.py
uv run pytest -q tests/test_autograd.py tests/test_linear.py tests/test_logprobs.py
```

The two SGD programs should print the same updates. Now look at the last example. Here are the four gradient rows from a local run, with the batch dimension omitted.

| Logit index | Gradient over the three vocabulary scores | Why? |
|---:|---|---|
| 0 | `[0, 0, 0]` | The next token is still in the prompt. |
| 1 | `[0.05, 0.10, −0.15]` | The next token is 2. This is half the gradient we derived above. |
| 2 | `[−0.10, 0.05, 0.05]` | The next token is 0. |
| 3 | `[0, 0, 0]` | There is no next token in the example. |

Row 1 belongs to the **last prompt position**. Masking out the logits at every prompt position would quietly throw away the first response prediction. Keep this example handy when we add tool replies.

So far, somebody supplied the correct next token. Imagine deleting the answer from each training example and keeping only a function that can check a complete attempt. If the model writes `1 1 1` and the checker returns zero, which of the three predictions should change? The next two lessons build a training loop that can work with that much less information.

[Next · REINFORCE](01-reinforce.md)
