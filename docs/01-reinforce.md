# 01 · How can an integer reward train a policy?

[All lessons](README.md) · [Previous · Autograd and token loss](00-autograd-and-token-loss.md)

Suppose a program lets you press one of three buttons. It pays one point for the last button and zero for the others. There is no differentiable path through a button press. There is one through the probability of choosing it.

## M1.1 · REINFORCE on a bandit

Before sampling anything, we can solve this particular problem exactly. Number the buttons 0, 1 and 2. If their probabilities are `[0.2, 0.3, 0.5]`, the expected reward is `0.2 × 0 + 0.3 × 0 + 0.5 × 1 = 0.5`. We could differentiate the probability of button 2 directly. Why bother sampling?

Now imagine the button is a complete program and the reward is whether it passes a test. We can afford to run a few programs. We can’t afford to list every program and find the ones that pass. REINFORCE gives us a way to estimate the gradient from the choices we actually tried.

In **reinforcement learning** (RL), a **policy** assigns probabilities to actions given a state. An **environment** responds to an action with consequences, including a reward. An **episode** runs from the initial state to termination or a limit. Its recorded path is a **trajectory**. A **bandit** is an environment with one decision per episode. Here the state is always the same and [bandit.py](../src/mini_rl/bandit.py) learns three logits.

Here’s how to read the notation alongside [`train_bandit`](../src/mini_rl/bandit.py).

| Symbol | Meaning here | In the program |
|---|---|---|
| θ | Three adjustable scores | `policy.logits` |
| πθ(a) | Probability of choosing button a | `dist.log_prob(actions)` returns its logarithm for each draw |
| R(a) | Points awarded for pressing a | `env.step(actions)` evaluates a batch |
| J(θ) | Mean reward over infinitely many draws | `rewards.mean()` estimates it from one batch |
| ∇ | Differentiate with respect to θ | `loss.backward()` computes the gradient of the loss we choose |

First write down the exact objective. Then multiply each term in its derivative by πθ(a) / πθ(a), which is one for every action with positive probability.

```text
J(θ)  = E[R(a)] = Σ_a πθ(a) R(a)
∇J(θ) = Σ_a R(a) ∇πθ(a)
      = Σ_a πθ(a) R(a) ∇log πθ(a)
      = E[R(a) ∇log πθ(a)]
```

The derivative treats the reward for a given choice as fixed. The identity in the third line is `∇log p = ∇p / p`. This score-function identity lets REINFORCE replace an expectation by a sample average. In [losses.py](../src/mini_rl/losses.py) the implementation fits in two lines.

```python
rewards = rewards.detach()
return -(rewards * log_probs).mean()
```

Why the minus sign? Our optimizer walks downhill. A reward of one makes the sampled action a target for the same negative log likelihood we used in [lesson 00](00-autograd-and-token-loss.md). A reward of zero switches that term off. The loss gives us a gradient to follow. To estimate expected reward, average the rewards themselves.

At equal logits the three probabilities are 1/3. For a single rewarded draw of button 2, the `p − one_hot` formula gives `[1/3,1/3,−2/3]`. A negative reward reverses the sign. See [test_reinforce.py](../tests/test_reinforce.py).

`Categorical.sample` draws integer actions. `dist.log_prob(actions)` indexes differentiable probabilities. The bandit can reuse the distribution in the same forward pass. A language model separates the expensive sampling path from the gradient path.

## M1.2 · Subtract what was already expected

What if every button pays one? There is nothing to learn. Yet in one draw we’ll still pick some button, and the update above will make it more likely. Here are the final probabilities from a local run of [the comparison](../examples/m1_2_baseline.py). Both runs averaged 1.0 reward over their last 20 steps.

| Weight on each sampled log probability | Button 0 | Button 1 | Button 2 |
|---|---:|---:|---:|
| Raw reward | 0.3419 | 0.2628 | 0.3953 |
| Reward minus the other draws’ mean | 0.3333 | 0.3333 | 0.3333 |

The first rule gives zero gradient **in expectation**. The second gives zero on every draw in this example. Here is why subtracting a suitable baseline b works. Hold the state fixed and choose b independently of the current action.

```text
E[b ∇log πθ(a)] = b Σ_a πθ(a) ∇log πθ(a)
                = b ∇Σ_a πθ(a)
                = b ∇1 = 0
```

An **advantage** is the amount by which an outcome beats its baseline. For independent draws from the same state, we can use the mean of the other draws. Now suppose just one of four attempts succeeds. Compare three ways to assign credit.

| Rewards [1, 0, 0, 0] | Winner | Each other draw |
|---|---:|---:|
| Reward minus mean of other three | 1 | −1/3 |
| Reward minus mean of all four | 0.75 | −0.25 |
| Centered and divided by population standard deviation, approximately | 1.732 | −0.577 |

Including the sample itself scales the centered result by 3/4 relative to leave-one-out here. Standardization changes the scale again. [advantages.py](../src/mini_rl/advantages.py) detaches rewards, and [test_advantages.py](../tests/test_advantages.py) checks equal rewards and the invalid singleton leave-one-out case.

## Extend a decision into a prefix

![Successive draws extend the prefix during rollout. Replay uses all recorded IDs in a causal forward and gathers current log probabilities.](assets/rollout-vs-training.svg)

[`PrefixPolicy`](../src/mini_rl/sequence.py) is a tiny table. The empty prefix is row 0. Taking action a in row s sends us to row `2s + 1 + a`. Trace the successful path in [the CPU demo](../examples/m2_grpo.py).

| Before the draw | Row s | Wanted action a | Probability to read |
|---|---:|---:|---|
| Empty | 0 | 1 | `probs[0, 1]` |
| `1` | 2 | 0 | `probs[2, 0]` |
| `1 0` | 5 | 1 | `probs[5, 1]` |

Initially all logits are zero. Each choice has probability 1/2, so the probability of success is 1/8. After training, multiply the same three table entries to get the new answer. That’s the calculation behind the final `Success probability` line in the README.

### What can eight guesses tell us?

Give that untrained policy eight independent tries. How often will at least one succeed? The chance of missing every time is `(7/8)⁸`. Subtract from one and you get about **65.6%**. A single try still succeeds only **12.5%** of the time. We changed the evaluation budget without touching a weight.

This is the idea behind **pass@k**. For each task, ask whether at least one of k attempts passed, then average over tasks. Here we can calculate that probability exactly for one task. Keep the policy fixed and draw independently for the formula `1 − (1 − p)ᵏ`. Copying one draw eight times leaves the chance at 12.5%.

The [agent lesson](06-agent-rl.md#can-you-score-without-calling-a-tool) takes this further. An answer can pass even when the agent ignores every tool instruction.

### Assign a reward to the path

For a longer sequence the same product can get tiny. Taking a logarithm turns it into a sum. That explains the `.sum(dim=-1)` in `trajectory_logprobs`. With a single terminal reward R, the sampled REINFORCE loss for this path is

```text
−R [log π(1 | empty) + log π(0 | 1) + log π(1 | 1 0)]
```

`rollout` runs under `torch.no_grad()`, saving states, actions and old log probabilities of shape `[B,H]` for B episodes of horizon H, plus rewards `[B]`. `train_sequence` replaces R with the leave-one-out advantage and evaluates the policy again at the recorded states. This replay of known choices is **teacher forcing**. A causal language model can score all known positions in parallel while each position sees only its prefix. Even a tool returning arbitrary text needs no derivative.

## Run the comparison

```bash
uv run python examples/m1_1_bandit.py
uv run python examples/m1_2_baseline.py
uv run pytest -q tests/test_reinforce.py tests/test_advantages.py tests/test_grpo.py
```

[m1_1_bandit.py](../examples/m1_1_bandit.py) should concentrate probability on button 2. In [m1_2_baseline.py](../examples/m1_2_baseline.py) every button pays one. Raw sampled gradients can still move the logits. Leave-one-out gives exact zeros, so the policy stays uniform. [test_grpo.py](../tests/test_grpo.py) checks that sequence replay agrees with sampled scores before an update.

The bandit derivation holds the state fixed. In a longer episode, changing the first action also changes the states we visit. For the general argument, see Lilian Weng’s [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/).

What if we want a second optimizer step from the same draws? The probabilities we just multiplied may already have changed. PPO (proximal policy optimization) uses a clipped surrogate to limit incentives when reusing draws. GRPO (group relative policy optimization) combines that idea here with comparisons among attempts at one task, without a learned value critic.

[Next · GRPO](02-grpo.md)
