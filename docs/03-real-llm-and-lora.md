# 03 · Can we recover the probabilities Qwen sampled from?

[All lessons](README.md) · [Previous · GRPO](02-grpo.md)

The [three-bit model](01-reinforce.md#extend-a-decision-into-a-prefix) gave each possible prefix its own row. For 30 bits the same trick would need `2³⁰ − 1` rows. And that’s with only two choices at each step.

A language model computes a row when we need it. Feed Qwen a prefix and the last position gives one score per vocabulary token. We can still sample one action, save its log probability and score it again later. Let’s check how much of our little experiment survives the swap.

| Operation | Three bits | Qwen arithmetic |
|---|---|---|
| Represent the state | Row number, e.g. 5 for `1 0` | Token IDs of the prompt and answer so far |
| Choose an action | Draw 0 or 1 | Draw one vocabulary token |
| Stop | After three draws | End-of-sequence token (EOS) or generation limit |
| Score the attempt | Did all bits match? | Does the stripped response equal the sum? |
| Update | Adjust the table entries | Adjust adapters inside the model |

## M3 · Change only a small part of Qwen

[llm.py](../src/mini_rl/llm.py) loads `Qwen/Qwen2.5-0.5B-Instruct` in FP32 with Transformers. The tokenizer formats a user message using the checkpoint chat template and adds the generation prompt. PEFT attaches low-rank adaptation (LoRA) to `q_proj` and `v_proj`. The model stays in evaluation mode, which still allows gradient computation.

![Frozen linear projection plus a rank-eight trainable path, with only the adapter state copied from Trainer to Rollout in later lessons.](assets/lora-and-sync.svg)

For a frozen projection W of shape `[out,in]`, learn A `[8,in]` and B `[out,8]`. The effective matrix is `W + (α/r) BA`. Here rank r is 8, α is 16, scaling is 2 and dropout is zero. This reduces trainable storage to `8(in + out)` elements per adapted projection. RL supplies the loss just as a supervised task could. The second replica in the diagram arrives in M4.

## Collect the behavior distribution

For `MathProblem(27, 38)`, [math_env.py](../src/mini_rl/math_env.py) accepts `" 65\n"` after stripping whitespace and rejects `"The answer is 65."`. [m3_llm_grpo.py](../examples/m3_llm_grpo.py) draws operands from 10 through 99 with a local Python RNG and seeds both that generator and PyTorch with 42.

`rollout_group` repeats one formatted prompt G times. It samples with one beam, temperature 1, top-k 0, top-p 1, repetition penalty 1 and a default limit of 12 new tokens. Identical rows can diverge on the first random draw. The backend returns generation scores for each position. Apply FP32 log-softmax and gather the exact sampled ID from each row. A transformed sampling distribution, for instance one with truncated support, would need its own matching scores.

![Rollout extends each prefix and saves behavior scores. A separate training pass scores the known sequence without drawing new tokens.](assets/rollout-vs-training.svg)

Let P be prompt length and R the generated width including any generation padding.

| Value | Shape | Meaning |
|---|---|---|
| `input_ids`, `attention_mask` | `[G,P+R]` | Full sequences and visible positions |
| `response_mask` | `[G,R]` bool | Generated tokens through the first EOS inclusive |
| `old_logprobs` | `[G,R]` FP32 | Behavior scores, zero outside the mask |
| Rewards, advantages | `[G]` FP32 | One per answer |
| Replay logits | `[G,P+R,V]` | One vocabulary vector per position |
| `response_logprobs` output | `[G,R]` | Compare only at valid response positions |

The response mask here is already response-relative. Avoid shifting it a second time. For P = 2, the first generated token at index 2 uses logit 1. The replay in [llm.py](../src/mini_rl/llm.py) starts with

```python
start = batch.prompt_len - 1
```

It slices both tensors from there and calls `token_logprobs`, which performs the shift. Replay disables the generation cache. A single FP32 logits tensor costs `4G(P+R)V` bytes before saved activations and log-softmax intermediates. LoRA leaves those costs in place.

## A replay you can check by hand

Take the fake model in [`test_response_logprobs`](../tests/test_llm.py). It sees `[0, 1, 2, 0]` with a two-token prompt. Here’s the entire lookup needed for its answer.

| Generated ID | Read scores from logit row | Probability of that ID |
|---|---:|---:|
| 2 | 1 | 0.7 |
| 0 | 2 | 0.6 |

The expected result is `[log(0.7), log(0.6)]`. Starting at row 2 would silently score token 2 **after the model had already seen it**. The shapes could still look plausible. This is a good reason to keep a test small enough to do the arithmetic yourself.

## What would a broken replay look like?

Suppose the rollout recorded probability 0.20 for a token and replay says 0.30. Both tensors have the right shape. But before a single optimizer step we already have a ratio of 1.5. A winning token would land on the [flat side of the clip](02-grpo.md#compare-probabilities-of-the-same-action) immediately.

Start with the first position where the two scores disagree. Print the token ID, the IDs before it and its mask bit on both paths.

- A mismatch at the first answer token is a reason to check the chat template and `prompt_len − 1`.
- If the differences start only after EOS, inspect which positions are being compared. Old scores are zeroed on padding.
- If the IDs, prefixes and mask match, check whether both paths normalized the same distribution. Sampling from a restricted vocabulary changes the denominator even when the chosen ID stays the same.

The [step-zero assertion](../examples/m3_llm_grpo.py#L101-L117) compares **log** probabilities. A difference of 0.03 corresponds to multiplying a probability by `exp(0.03) ≈ 1.0305`. That check and the 0.2 clip answer different questions. The check asks whether we can reproduce a draw’s probability before training. The clip changes the objective as training moves the policy.

## Check before updating

```bash
uv run pytest -q tests/test_llm.py
uv run python examples/m3_llm_grpo.py --device cpu --steps 1 --group-size 4 --update-epochs 2
```

The first command uses [test_llm.py](../tests/test_llm.py) with a fake model. The second can download weights. On step zero the driver compares valid old and replayed log probabilities with absolute tolerance 0.03 and relative tolerance zero. Expect ratios near one for matched policies. Precision, padding, kernels or different sampling transformations can disturb agreement. Inspect IDs, mask and generation settings before relaxing a check.

Equal rewards skip the group. Otherwise AdamW updates trainable parameters at learning rate 0.0001. If parameters change the script saves adapter and tokenizer files under `checkpoints/m3-lora`. A single skipped step gives no evidence about convergence.

**Check yourself** — Which state would another machine need to sample the updated policy? The same base and tokenizer plus the current adapter suffice for rollout. The optimizer's moments belong to training.

[Next · Rollout and Trainer](04-rollout-and-trainer.md)
