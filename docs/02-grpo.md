# 02 · Can we train on the same answers twice?

[All lessons](README.md) · [Previous · REINFORCE](01-reinforce.md)

Generating a trajectory takes one decision at a time. Once we have it, can we train on it four times? After the first step, the probabilities of the sampled answers may have changed. We need a record of both.

## M2 · Compare four attempts at one task

A **group** contains G independently sampled attempts at the same task. A **training batch** can contain several such groups. Each trajectory here gets one scalar reward, even when it took many actions.

![Four attempts at one task, two successes and two failures, with group-normalized advantages and action-only loss positions.](assets/grpo-group.svg)

Take rewards `[1,1,0,0]`. Their mean is 0.5. The sum of squared deviations is 1. Divide by four for the population variance 0.25, then take the square root to get 0.5. [advantages.py](../src/mini_rl/advantages.py) uses `correction=0` on the last dimension.

```text
A_i = (R_i − mean) / (std + 1e−8)
A   ≈ [1, 1, −1, −1]
```

Each action of trajectory i shares A_i. If all four rewards match, the numerator is zero and epsilon keeps the division defined. Splitting this example into two pairs **before** normalization would make both pairs constant and erase the entire signal. Normalize first, then slice.

## Compare probabilities of the same action

At position t the behavior policy sampled a specific action under a specific prefix. Store its log probability. Replay gives a differentiable current log probability. Dividing the two probabilities gives

```text
r_t = π_current(a_t | prefix) / π_behavior(a_t | prefix)
    = exp(new_logprob_t − old_logprob_t)
```

Logits have arbitrary offsets. Subtracting raw logits would miss the two normalization constants. For a change from 0.20 to 0.30 the ratio is 1.5. [losses.py](../src/mini_rl/losses.py) detaches old scores and advantages and computes

```python
ratio = torch.exp(log_ratio)
```

For a fixed prefix, weighting a sampled action by this ratio replaces its behavior probability in the expectation with its current probability, since `π_behavior(a) × r = π_current(a)` wherever the denominator is positive. Clipping deliberately limits that correction.

We would like to increase the probability of better attempts and decrease that of worse ones. With ε = 0.2, the token objective to **maximize** is

```text
S(r,A) = min(r A, clamp(r, 1−ε, 1+ε) A)
```

![For advantage plus one the objective flattens above 1.2. For minus one it flattens below 0.8. Both panels plot the objective before negation.](assets/clipped-objective.svg)

| Ratio | A = +1 | A = −1 |
|---:|---:|---:|
| 0.5 | 0.5 | −0.8 |
| 1.0 | 1.0 | −1.0 |
| 1.5 | 1.2 | −1.5 |

At 1.5 the positive action earns no further increase. The negative one still has a corrective slope. At 0.5 the roles reverse. Clipping removes an incentive on one side. It does not enforce a hard interval on actual ratios.

## Read the update loop

1. [grpo.py](../src/mini_rl/grpo.py) calls `rollout` once per group. It holds `batch.old_logprobs` and the advantages fixed for all update epochs (four by default).
2. Each epoch, [sequence.py](../src/mini_rl/sequence.py) gathers fresh `[G,H]` action scores. `grpo_loss` negates the clipped objective and averages the fixed-size tensor. With a mask it zeros excluded log ratios before exponentiation, averages valid losses **within each row**, then averages rows. A two-token response and a ten-token response have equal total weight.
3. Each epoch clears gradients, backpropagates and takes one SGD step. M2 still runs these steps for equal rewards. Later drivers can skip a batch and leave its logical version unchanged.

## How can a loss of zero teach anything?

Take the four rewards from the figure and simplify each attempt to one button press. The two winners pressed 1 and the other two pressed 0. Give button 1 a single adjustable logit z and keep button 0’s logit at zero. At z = 0 both buttons have probability 1/2. Freeze the behavior probabilities there.

With p = π(1), the two winning ratios are each `2p`. The two losing ratios are each `2(1−p)`. Close to z = 0 all four ratios are inside the clipping interval, so the loss simplifies to

```text
L = −[2 × (+1) × 2p + 2 × (−1) × 2(1−p)] / 4
  = 1 − 2p
```

At p = 1/2 the loss is exactly zero. Nudge p to 0.51 and it falls to −0.02. There’s a downhill direction! Since `p = sigmoid(z)`, the derivative at z = 0 is `−2p(1−p) = −0.5`.

Try it with the repository’s loss on CPU. This small experiment fixes the four draws by hand so you can change one thing at a time.

```bash
uv run python - <<'PY'
import torch
from mini_rl.advantages import group_relative_advantages
from mini_rl.losses import grpo_loss

z = torch.tensor(0., requires_grad=True)
actions = torch.tensor([1, 1, 0, 0])
adv = group_relative_advantages(actions.float())
scores = torch.stack([torch.tensor(0.), z])
new = scores.log_softmax(0)[actions, None]  # four rows, one action each
old = new.detach()
loss = grpo_loss(new, old, adv)
loss.backward()
print(loss.item(), z.grad.item())
PY
```

The local run printed `0.0 -0.5`. The call to `detach()` matters even here. It freezes the denominator for differentiation. If we let both sides of the ratio depend on the same z, we would just differentiate p / p, a constant.

Replace `actions.float()` in the advantage calculation with `torch.ones(4)`. The scalar loss stays at zero. The gradient now vanishes too, because the four rewards are identical. This is why the later drivers check the rewards before deciding to skip.

The ratio partially corrects for the older action distribution. Clipping and using individual token ratios leave bias, especially when prefixes themselves become unlikely. The objective uses the stored behavior policy for the ratio. A separate frozen reference model would serve a different purpose, penalizing divergence from an anchor distribution. There is no full trajectory importance product, reference-policy KL penalty or critic here. Treat this as a small GRPO variant.

## Does a shared first token cancel out?

Two replies start with the same token in the same context. One wins and gets advantage +1. The other loses and gets −1. Should the model change how often it starts that way?

Look at the [masked reduction](../src/mini_rl/losses.py). At a probability ratio of one, the derivative of the loss with respect to a chosen token’s new log probability is `−A / (2 × length)` for this pair. Here length counts only the selected actions. The factor of two averages the two replies.

| Actions in winner / loser | Derivative for winner | Derivative for loser | Sum of derivatives |
|---|---:|---:|---:|
| 2 / 2 | −0.250 | +0.250 | 0 |
| 4 / 2 | −0.125 | +0.250 | +0.125 |
| 2 / 4 | −0.250 | +0.125 | −0.125 |

Try it by changing just the mask. These synthetic log probabilities are independent inputs to the loss. We sum their first-column derivatives to see what a single shared score would receive.

```bash
uv run python - <<'PY'
import torch
from mini_rl.losses import grpo_loss

for lengths in [(2, 2), (4, 2), (2, 4)]:
    mask = torch.arange(4) < torch.tensor(lengths)[:, None]
    scores = torch.full((2, 4), -1.0, requires_grad=True)
    adv = torch.tensor([1., -1.])
    loss = grpo_loss(scores, scores.detach(), adv, loss_mask=mask)
    loss.backward()
    print(lengths, scores.grad[:, 0].tolist(), scores.grad[:, 0].sum().item())
PY
```

The local CPU run gave the three sums above. Equal lengths cancelled the direct contribution. When the winner was longer, gradient descent on the shared score alone would **lower** it, even though the winning reply began that way too. The other tokens also update shared model weights, so this calculation cannot tell us the net change after an optimizer step.

[Agent replay](../src/mini_rl/agent_training.py#L291-L332) also averages inside each trajectory. In that code a long tool observation can increase memory use without increasing the action count in this denominator.

## When does success stop teaching us?

Run the three-bit training loop and count how many groups contain both a win and a loss. Before you run it, predict what happens as the policy approaches a perfect score.

```bash
uv run python - <<'PY'
import torch
from mini_rl.grpo import train_grpo
from mini_rl.sequence import SequenceEnv

torch.manual_seed(42)
policy, history = train_grpo(SequenceEnv([1, 0, 1]))
for start in (0, 100, 200):
    block = history[start:start + 100]
    print(start, sum(r == 0 for r in block), sum(0 < r < 1 for r in block),
          sum(r == 1 for r in block))
p = policy.logits.detach().softmax(-1)
success = (p[0, 1] * p[2, 0] * p[5, 1]).item()
print(success, 1 - success**64 - (1 - success)**64)
PY
```

Here is one local CPU run with seed 42 and the [driver defaults](../src/mini_rl/grpo.py) of 64 attempts per group and four update epochs. Each row covers 100 groups.

| Rollout steps | All wrong | Mixed | All correct |
|---|---:|---:|---:|
| 0–99 | 0 | 91 | 9 |
| 100–199 | 0 | 47 | 53 |
| 200–299 | 0 | 22 | 78 |

In the last 100 groups, the code still called `optimizer.step()` 400 times. **312 of those calls** came from all-correct groups with zero advantages. With the plain SGD used here they leave the logits alone. A counter of optimizer calls would hide that.

The last line gives a second check. Freeze the final policy. With independent attempts of success probability p, the chance of a mixed group is `1 − p⁶⁴ − (1 − p)⁶⁴`. The two subtractions remove all wins and all losses. At the final `p ≈ 0.996734` the chance is only **18.9%**. The observed 22 mixed groups came from a policy still changing during those 100 steps. Later, [dynamic filtering](05-async-rl.md#why-a-busy-producer-can-starve-the-trainer) will turn this same arithmetic into a queueing problem.

## Run and inspect

```bash
uv run python examples/m2_grpo.py
uv run pytest -q tests/test_grpo.py
```

[m2_grpo.py](../examples/m2_grpo.py) uses seed 42 and groups of 64. Compare the exact success probability (the product along states 0, 2 and 5) with ten fresh draws. [test_grpo.py](../tests/test_grpo.py) checks clipping, masks, detachment, alignment and training.

**Check yourself** — What goes wrong if you overwrite the old scores each epoch? The ratio resets to one at the new parameters and loses the comparison with the actual sampler. Next we must preserve those scores for a vocabulary much larger than two.

[Next · Real LLMs and LoRA](03-real-llm-and-lora.md)
