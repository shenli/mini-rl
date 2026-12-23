# An introduction to reinforcement learning

[All lessons](README.md) · [Setup](../README.md#quick-start) · [Further reading](further-reading.md)

A program picks three bits, one at a time. It writes `1 0 0`. The judge gives it zero points.

**Was the first bit a mistake?**

The [judge](../src/mini_rl/sequence.py) fits in two lines of Python. We can cheat and look. It awards one point for `1 0 1` and zero for everything else. The program made two good choices and one bad one. The only feedback it received was the same zero it would have earned for `0 1 0`.

That gap between what happened and what the learner can infer is the **credit assignment** problem. It’s worth spending some time on a game this small. We can work out exactly how much credit each choice deserves, then see what a training loop can recover from just the final scores.

[The game](#what-does-the-learner-get-to-see) · [Return](#what-are-we-trying-to-maximize) · [Value](#was-the-first-bit-a-mistake) · [Learning](#how-do-we-improve-the-policy) · [Language models](#what-changes-when-an-action-is-a-token)

For a wider tour of the field, see Lilian Weng’s [A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/). Here we’ll keep coming back to the same three decisions so we can check the math against the code.

## What does the learner get to see?

Imagine two ways to teach this game. In **supervised learning** we could provide `1 0 1` as a demonstration. After the prefix `1 0` the next training target would be `1`. We can ask the model how much probability it assigned to that bit and increase it.

In **reinforcement learning** (RL) the learner chooses what to try. It observes the consequences and adjusts its strategy to earn more reward over repeated attempts. Pick `0` first and the next decision is about what to write after `0`. The learner just chose part of its own training data.

Here’s the vocabulary for one attempt.

| Before the choice | Action | Next prefix | Reward at this step |
|---|---|---|---:|
| Empty | `1` | `1` | 0 |
| `1` | `0` | `1 0` | 0 |
| `1 0` | `0` | `1 0 0` | 0 |

The **agent** makes decisions. Its **policy** is the rule it uses to choose an **action**. Write `π(0 | 1)` for the probability of writing a zero given that we’ve written a one. A policy can flip a coin, always make the same choice, or consult a neural network to get its probabilities.

The **environment** determines what happens next. In this game the transition appends a bit. At the end, the environment supplies a **reward**, the numeric score. One play from start to finish is an **episode**. Running the policy to collect experience is a **rollout**. The resulting record is a **trajectory**. The table shows intermediate rewards as zeros. The code only calls `SequenceEnv.reward` once, after the last choice.

### How much history do we need?

Suppose we remember only the latest bit. Both `0 0` and `1 0` end in zero. Appending a one pays out in just one case. Remembering the latest bit loses something important.

A **state** contains enough information to predict the distribution of the next state and reward given the action. Once we know it, earlier history adds nothing to that prediction. This is the **Markov property**. For the fixed target in this game the whole prefix works. It tells us which choices we’ve made and how many remain.

A **Markov decision process** (MDP) describes such a problem with states, actions, transition and reward rules, and a way of valuing future rewards. Here the starting state is empty and the **horizon** is three choices. Reduce it to one choice and you get the [bandit](../src/mini_rl/bandit.py) in lesson 01. There’s still uncertainty about what pays, but a choice can no longer change which decision comes next.

An **observation** is what the agent gets to see. Later our agent will see a prompt asking for the sum of two hidden numbers. Two stores can produce identical prompts and require different answers. The environment knows the records. The agent has to ask.

## What are we trying to maximize?

A reward tells us what just happened. The **return** from a decision adds up the rewards still to come, including the one for that decision. With three choices, the return from the start is

```text
G₀ = r₁ + γ r₂ + γ² r₃
```

The **discount factor** γ sets how much a delay matters. A point on the third choice contributes 0.81 at the start if γ is 0.9. Here we give it full weight. Every decision in a successful play gets a return of one, even though the first two choices pay nothing immediately. The training code can just reuse the final score. There’s no discount parameter to set.

A policy’s objective is its **expected return**. Imagine playing again and again from the start without changing the policy. What would the average score approach? For this binary reward and γ = 1, that number is exactly the chance of winning.

[`PrefixPolicy`](../src/mini_rl/sequence.py) starts with two equal scores in every row. These raw scores are called **logits**. The **softmax** function exponentiates each score and divides by the sum of those exponentials. Two zeros give us two ones divided by two, so each bit has probability ½. A fresh policy wins with probability `½ × ½ × ½ = ⅛`.

What if we always picked the first of the tied scores? We’d keep writing `0 0 0`. **Exploration** tries choices whose consequences we’re uncertain about. **Exploitation** uses what we already know to collect reward. Sampling lets the policy try both bits early on and favor the more promising one as it learns. Sampling alone offers no guarantee of finding a rare success. With 20 fair bits and one winning string, the chance per attempt drops to one in 1,048,576.

## Was the first bit a mistake?

Freeze the policy at fair coins. Pause the game just after the first `1`. Four endings are possible and one wins. If we restart from here many times, the average score approaches ¼. Pause after `1 0` instead and it approaches ½.

That prediction is the **state value**, written `Vπ(s)`. It depends on how we’ll play from here. A player who knows the answer can win every time from `1 0`. The fair coin wins half the time.

![Under a fair policy the chance of success rises from one eighth to one quarter to one half along the correct prefixes. Each wrong branch makes success impossible.](assets/prefix-values.svg)

Read the figure backwards. At `1 0` we’ll either win or lose with equal probability. At `1` we’ll either reach a state worth ½ or one worth zero. At the start we’ll either reach a state worth ¼ or one worth zero.

```text
Vπ(1 0)   = ½ × 1   + ½ × 0 = ½
Vπ(1)     = ½ × ½   + ½ × 0 = ¼
Vπ(empty) = ½ × ¼   + ½ × 0 = ⅛
```

That’s the **Bellman expectation equation** applied three times. The value here is the average of the immediate reward plus the discounted value of the next state, weighting each outcome by its probability. After the game ends there’s no future value left. The last point comes from the reward itself.

Now force one choice and let the policy play the rest. The expected return of that experiment is the **action value** `Qπ(s, a)`. The **advantage** of that choice is how much it improves on letting the policy choose as usual.

```text
Aπ(s, a) = Qπ(s, a) − Vπ(s)
```

| Choice in our losing play | Value before | Value of forcing this choice | Advantage |
|---|---:|---:|---:|
| Start with `1` | ⅛ | ¼ | +⅛ |
| After `1` write `0` | ¼ | ½ | +¼ |
| After `1 0` write `0` | ½ | 0 | −½ |

**The first bit doubled our chances.** It was a good decision under this policy even though we lost. We could calculate that because we knew every possible ending. The learner saw one.

### Check the calculation on a CPU

Run this from the repository root after [setup](../README.md#quick-start). There are only eight possible plays, so we can send every one to the actual judge. Equal probabilities let us average the scores of the rows with a given prefix.

```bash
uv run python - <<'PY'
from itertools import product
import torch
from mini_rl.sequence import SequenceEnv

plays = torch.tensor(list(product((0, 1), repeat=3)))
scores = SequenceEnv([1, 0, 1]).reward(plays)

def value(prefix):
    matches = (plays[:, :len(prefix)] == torch.tensor(prefix)).all(dim=1)
    return scores[matches].mean().item()

play = [1, 0, 0]
for t, bit in enumerate(play):
    before = value(play[:t])
    forced = value(play[:t + 1])
    print(play[:t], bit, before, forced, forced - before)
PY
```

`plays` has shape `[8, 3]` and `scores` has shape `[8]`. For a complete play the function returns the observed payoff. Try changing only `play` to `[0, 0, 0]`. The first choice costs ⅛. After that, every ending loses, so the other two choices have zero advantage. If you change the policy to biased coins, the simple average over endings stops working. You’d have to weight each ending by its conditional probability.

## How do we improve the policy?

We’ve been **evaluating** one policy. To **improve** it we could choose the action with the higher Q at each prefix and break ties arbitrarily. Repeating evaluation and improvement is the idea behind policy iteration. Working backwards through a known model of the environment like this is a form of **dynamic programming**. Here a model of the environment means a way to predict transitions and rewards. A language model used as a policy has a different job.

What if all we can afford is a handful of plays? We can learn from those directly. This is called **model-free** learning because we can skip building a predictor of the environment’s responses.

- **Monte Carlo** estimates value by averaging the returns we actually observed. The first time we reach `1 0` and lose, our estimate from that one visit is zero. More visits can correct it.
- **Temporal-difference learning** can update a prediction using the next prediction. Suppose our current estimate at `1 0` is 0.4. After moving there from `1` with zero immediate reward, we can move our estimate at `1` toward `0 + 1 × 0.4` before the game ends. Using an estimate in the target is called **bootstrapping**.
- A **policy gradient** tells us how changing each parameter would affect expected return. We can make a sampled action more likely when the outcome exceeded expectations and less likely when it fell short. A learned value predictor can supply those expectations. That combination is called **actor–critic**.

mini-rl takes the policy gradient route. The simplest version, **REINFORCE**, gives each sampled choice a weight equal to its return. A winning trajectory increases the likelihood of its choices. Our losing play has weight zero. Subtracting a **baseline**, a score we could normally expect, lets a loss count as a disappointment too.

Here’s the whole objective used by [`reinforce_loss`](../src/mini_rl/losses.py). The caller can pass baseline-adjusted scores in `rewards`.

```python
rewards = rewards.detach()
return -(rewards * log_probs).mean()
```

Suppose a winning choice had probability ½. Its contribution before averaging is `−log(½) ≈ 0.69`. Raise the probability to ¾ and that number falls to about 0.29. The minus sign lets an **optimizer**, the program that adjusts the parameters to reduce a loss, make the winning choice more likely. A negative weight reverses the incentive.

How does the optimizer know which way to move? A **derivative** tells us how fast the loss changes as we nudge one parameter. The **gradient** collects those derivatives for all parameters. Here `detach()` treats the scores as fixed. We only need derivatives through the policy that assigned the probabilities. The judge can be an ordinary Python function.

There’s a subtle loss of information here. [Group relative policy optimization (GRPO)](02-grpo.md) compares whole attempts at the same task. If one of four wins, the other three all score below the group average. Every chosen bit in `1 0 0` gets the same negative weight, **including the good first bit**. That group score estimates relative performance of the attempt. It can’t reproduce the three exact advantages above from one outcome. [Lesson 02](02-grpo.md#does-a-shared-first-token-cancel-out) looks at what happens when the winner also starts with `1`.

## What changes when an action is a token?

A language model chooses a **token**, often part of a word, from a vocabulary. Its prefix can contain a user question, earlier choices and replies from tools. A series of token choices might spell out one instruction to look up a number. At the environment boundary that whole tool call is one action. At training time we score the tokens that produced it.

In the [scripted example](../examples/m6_1_agent_rollout.py) the first lookup reveals 17. Submitting 17 immediately fails. Another lookup reveals 25 and makes it possible to submit 42. The second lookup earns no immediate reward. It changes what the agent knows when it makes its next decision.

```bash
uv run python examples/m6_1_agent_rollout.py
uv run pytest -q tests/test_grpo.py tests/test_agent.py
```

Read the first two trajectories. Which parts did the agent choose? The returned numbers belong in the context for future choices. The [action mask](06-agent-rl.md) keeps them out of the loss as direct targets.

### What if the policy changes before the answer arrives?

The **behavior policy** chose the actions. The **current policy** is the one we’re training. When we collect fresh data with the policy we’re updating, we’re learning **on-policy**. Reuse the same data after an update and it came from a different policy. Learning about one policy from another’s experience is **off-policy** learning. The later lessons track how likely each choice was under both policies and how old an attempt can get before we discard it.

One question remains even for a single fresh attempt. How can a computer differentiate a probability when the thing we sampled is an integer? We’ll start with one multiplication and build up to that gradient.

[Next · Autograd and token loss](00-autograd-and-token-loss.md) · [All lessons](README.md)
