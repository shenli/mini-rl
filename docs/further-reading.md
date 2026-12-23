# What would convince you the agent learned?

[All lessons](README.md) · [Previous · Staleness-aware scheduling](09-staleness-aware-scheduling.md) · [Introduction](intro-to-rl.md)

We ended [lesson 09](09-staleness-aware-scheduling.md#what-the-four-runs-tell-us) with a choice between four schedulers. We could tell which one delivered the most action tokens per second. We couldn’t tell which one taught the agent fastest.

Suppose we add two more counters. We measure how often the agent succeeds and how often the Trainer gets a group containing both wins and losses. A mixed group gives [GRPO](02-grpo.md) something to compare. If we can keep those groups coming, what could still go wrong?

[One last experiment](#two-judges-one-policy) · [An evaluation plan](#how-would-we-test-the-lookup-agent) · [Reading paths](#where-to-go-next)

## Two judges, one policy

Return to [the three-bit game](intro-to-rl.md). We’ve already written `1 0`. This time a coin flip selected one of two judges at the start of the group. One rewards `1 0 0`, the other rewards `1 0 1`. The chosen judge scores all four attempts. The policy sees exactly the same prefix every time. It never sees which judge we picked or the results of earlier attempts.

Compare two policies. One always finishes with zero. The other flips a fresh fair coin for the last bit of each attempt.

| Averaged over both judges | Always zero | Fair coin |
|---|---:|---:|
| Chance of a correct first try | ½ | ½ |
| Chance of at least one success in four tries | ½ | 15/16 |
| Chance of a mixed group | 0 | 14/16 |

These are exact probabilities for the thought experiment. For the fair coin each judge sees 16 equally likely four-bit patterns. Only one pattern misses every time. Two patterns give uniform rewards. The remaining 14 have a winner and a loser.

The fair coin looks promising. It covers more tasks with retries and keeps the training queue supplied. **Can we train it past 50% on the first try?**

Let `p` be the probability of ending with one. With equal chances of either judge, the expected reward of a single attempt is

```text
½ × (1 − p) + ½ × p = ½
```

Every possible setting of `p` ties. There’s no clue in the input that would tell the policy when to use which answer. Even a perfect optimizer can’t supply a missing observation.

### Watch the gradients cancel

Pick one of the 14 mixed patterns. Give the identical four last bits to each judge. [`SequenceEnv.reward`](../src/mini_rl/sequence.py) scores the complete strings. [`group_relative_advantages`](../src/mini_rl/advantages.py) then compares scores **within each judge’s group**.

![The same four last bits yield opposite advantage signs under the two judges. The two gradients for the logit of one cancel in an equally weighted update.](assets/opposite-gradients.svg)

Run this on a CPU after [setup](../README.md#quick-start). The first two bits are fixed context. We differentiate only the last decision, so [`grpo_loss`](../src/mini_rl/losses.py) receives log probabilities of shape `[4, 1]` and advantages of shape `[4]` per judge. We evaluate both gradients at the same policy before taking any step.

```bash
uv run python - <<'PY'
import torch
from mini_rl.advantages import group_relative_advantages
from mini_rl.losses import grpo_loss
from mini_rl.sequence import SequenceEnv

bits = torch.tensor([0, 1, 0, 1])
plays = torch.tensor([[1, 0, b] for b in bits.tolist()])
logits = torch.zeros(2, requires_grad=True)
gradients = []
for target in (0, 1):
    rewards = SequenceEnv([1, 0, target]).reward(plays)
    advantage = group_relative_advantages(rewards)
    current = logits.log_softmax(dim=0)[bits, None]
    loss = grpo_loss(current, current.detach(), advantage)
    grad, = torch.autograd.grad(loss, logits)
    gradients.append(grad)
    print(target, advantage.tolist(), grad.tolist())
print("Mean gradient", torch.stack(gradients).mean(dim=0).tolist())
PY
```

The stored and current log probabilities agree, so every ratio starts at one. Detaching the stored copy lets the derivative flow only through the current policy. [Lesson 02](02-grpo.md#how-can-a-loss-of-zero-teach-anything) explains why the loss can be zero while its gradient is nonzero.

For the judge who wants zero, the gradient of the loss with respect to the two logits is `[−0.5, +0.5]`. Gradient descent subtracts it, so the score for zero goes up. The other judge gives `[+0.5, −0.5]`. The mean is exactly zero.

We reused the same draws on purpose. Two independently sampled groups can produce a nonzero update by chance. The single-attempt ceiling still holds for a fresh, hidden, equally likely judge. Try replacing `bits` with `[0, 0, 0, 1]`. Each gradient changes magnitude. The cancellation survives.

Now imagine revealing the judge in the prompt. A policy with a separate row per judge can move those rows in opposite directions and eventually get both right. The lookup agent has a more interesting option. It can **choose an action that reveals the missing information**.

## How would we test the lookup agent?

In [lesson 06](06-agent-rl.md#can-you-score-without-calling-a-tool), guessing earned points without any tool calls. Suppose we inspect a winning trajectory and see two correct lookups followed by the right answer. Did the model use the second reply? It could have guessed after going through the motions.

Try a paired test. Hold the instruction and the first reply fixed. Change one hidden value in [`LookupSumTask.records`](../src/mini_rl/lookup_env.py) and give the agent a fresh environment. Here is a proposed test case, with the answers calculated by hand.

| Case | Apple | Banana | Expected answer |
|---|---:|---:|---:|
| Original | 17 | 25 | 42 |
| One value changed | 17 | 26 | 43 |
| Only the unused orange changes | 17 | 25 | 42 |

Check which keys the agent read, which values appeared in its history, and whether it got **both** members of the relevant pair right. A constant 42 passes the first and last rows. Even an agent that reads both keys fails the middle case if it keeps answering 42. For a stochastic policy repeat across many pairs and seeds. One changed answer could be luck.

For a scheduler comparison, I’d keep three records separate.

1. **What the agent learned.** Set aside tasks before training. Evaluate frozen snapshots at fixed elapsed times on the same tasks, with the same decoding settings, tool budget and turn cap. Count truncations as failures as the [verifier](../src/mini_rl/lookup_env.py) does. Report first-try success and paired success. Give retries their own column and state the budget.
2. **What the Trainer saw.** Count uniform wins, uniform losses and mixed groups before filtering. Track policy lag and skipped updates. Keep evaluation outside the training queue. [Filtering](05-async-rl.md#why-a-busy-producer-can-starve-the-trainer) changes the task mix.
3. **What it cost.** Record wall time, action tokens generated and consumed, tool calls and peak memory. State whether evaluation time is included. Plot held-out success against both elapsed time and consumed actions. A faster sampler and a more informative sample can each shorten time to a target score.

The [historical measurements](benchmarks.md) support comparisons of resource use and throughput. Those runs didn’t collect this held-out learning curve. The paired test and evaluation plan are suggestions for a new experiment.

## Where to go next

Pick the question you still have. Each reading below gives you something specific to look for when you come back to the code.

### How do you learn when the reward is a long way off?

Start with Lilian Weng’s [A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/). Read the Bellman equations and then the sections on Monte Carlo and temporal-difference learning. For a lecture version, use [David Silver’s lectures 2–5](https://www.davidsilver.uk/teaching/). Sutton and Barto’s [Reinforcement Learning, second edition](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) is the book to work through with a pencil.

Go back to the [fair-coin tree](intro-to-rl.md#was-the-first-bit-a-mistake). At prefix `1` the current policy is worth ¼. The best possible policy is worth 1. Find the step in the Bellman equations where averaging over actions gives way to choosing the best action. That one change explains why estimating how well we play and finding how well we *could* play are different problems.

### Where would a critic get its targets?

Follow [Spinning Up’s policy gradient derivation](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) alongside [lesson 01](01-reinforce.md). Then read [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) for a way to combine prediction errors over several time scales. A **critic** estimates future return from a state. The actor uses that prediction to judge how surprising an outcome was.

On a successful `1 0 1` run, use the exact values from the introduction. With γ = 1, the one-step prediction error is `reward + next value − current value`. The three errors are ⅛, ¼ and ½. They add to ⅞, the final return minus the start value. Compare those three signals with the one weight per trajectory in [`group_relative_advantages`](../src/mini_rl/advantages.py).

### Which parts of PPO and GRPO are we using?

Read the clipped objective in [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) alongside the [two slopes in lesson 02](02-grpo.md). Then turn to section 4 of [DeepSeekMath](https://arxiv.org/abs/2402.03300) and identify the policy that generated the answer, the policy being updated and the reference policy.

[`grpo_loss`](../src/mini_rl/losses.py) uses the first two for a probability ratio. The paper also includes a penalty for divergence from a reference policy. mini-rl omits that penalty and has no learned critic. A saved old log probability in a trajectory tells us how likely the sampled action was at collection time. It doesn’t tell us what an independent reference model would predict.

### Who decides what counts as a good answer?

[InstructGPT](https://arxiv.org/abs/2203.02155) describes training from demonstrations, human comparisons and a learned reward model. Compare that pipeline with our [integer equality check](../src/mini_rl/lookup_env.py). Which failures could a human ranking two transcripts distinguish even when their final answers agree?

For another way to organize the conversation, read [ReAct](https://arxiv.org/abs/2210.03629) and mark each action and observation in a worked example. Then open [the token recording code](../src/mini_rl/agent_llm.py). Which spans would become context and which would receive a policy gradient here?

### How do we estimate success if retries are allowed?

[Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) develops a pass@k estimator from a finite pool of samples. Suppose one of four sampled attempts passed. Of the six possible pairs drawn without replacement, three contain that success. The estimate for pass@2 is ½. Plugging the observed success fraction straight into `1 − (1 − ¼)²` gives 7/16 instead.

Explain the difference using [lesson 01](01-reinforce.md#what-can-eight-guesses-tell-us). There we knew the underlying probability. Here we estimated it from four draws. Keep the unit of evaluation fixed too. A test harness that can identify a passing program among several candidates gives the system a capability a user reading one unverified answer may lack.

### What if the learner changes while the agent is acting?

Read section 4 of [IMPALA](https://arxiv.org/abs/1802.01561). V-trace uses behavior and target policy probabilities to correct value targets when actors and the learner have different policies. Then inspect the [admission and cancellation rules](09-staleness-aware-scheduling.md). mini-rl limits how far behind a group can fall by counting versions. It doesn’t implement V-trace.

Try these two CPU tests side by side.

```bash
uv run pytest -q tests/test_grpo.py::test_grpo_clipping \
  tests/test_agent_async.py::test_publish_prunes_stale_buffer
```

One test changes a probability ratio and checks a derivative. The other changes a version and checks which groups survive. Why can an update that barely moves any probability still expire an entire group?

We began by asking whether the first bit of a losing attempt was a mistake. Now we can ask a harder question about a winning attempt. **What information did the agent use, and what would it do if that information changed?** Changing 25 to 26 gives us a way to find out.

[Back to the introduction](intro-to-rl.md) · [All lessons](README.md) · [Architecture](architecture.md) · [Benchmarks](benchmarks.md)
