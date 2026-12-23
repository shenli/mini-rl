# From three bits to an asynchronous agent

Start with a model small enough to write down on paper. It guesses three bits, gets one point for `1 0 1` and zero for everything else. By the end, a language model will spend several turns looking up numbers before it finds out whether it earned that one point. In both cases the puzzle is the same. **Which decisions should become more likely?**

[Install and run](../README.md#quick-start) · [Runtime contracts](architecture.md) · [Experiments](benchmarks.md)

## Read the series

Start with [An introduction to reinforcement learning](intro-to-rl.md). A model gets zero points for a three-bit answer. Can we tell which of its choices were good?

| Chapter | Question |
|---|---|
| [00 · Autograd and token loss](00-autograd-and-token-loss.md) | Which predictions should change? |
| [01 · REINFORCE](01-reinforce.md) | How can an integer reward train a policy? |
| [02 · GRPO](02-grpo.md) | Can we train on the same answers twice? |
| [03 · Qwen and LoRA](03-real-llm-and-lora.md) | Can we recover the probabilities Qwen sampled from? |
| [04 · Rollout and training](04-rollout-and-trainer.md) | Who owns the model during training? |
| [05 · Asynchronous RL](05-async-rl.md) | How old is the next batch? |
| [06 · Tool use](06-agent-rl.md) | Who wrote each token? |
| [07 · Memory and batching](07-memory-and-batched-generation.md) | Which batch should get smaller? |
| [08 · Asynchronous agents](08-fully-async-agent-rl.md) | Which agents can share a generation call? |
| [09 · Scheduling](09-staleness-aware-scheduling.md) | When should an agent stop working? |

Finish with [What would convince you the agent learned?](further-reading.md) Run the two-judge experiment, design a held-out evaluation and pick a [reading path](further-reading.md#where-to-go-next).

**Working on a CPU?** The introduction, chapters 00–02, the scripted half of 06 and the closing experiment all run without model downloads. Every chapter has CPU tests. Run commands from the repository root after `uv sync`.

**Here for the systems work?** Start with the [group example](02-grpo.md), then jump to [process boundaries](04-rollout-and-trainer.md) or [the threaded runtime](08-fully-async-agent-rl.md). Use the [code map](#code-map) to find each implementation and its tests.

## Start with a symptom

If you have a failing run open, pick the closest observation. The calculations and tests below work without downloading a model.

| Observation | First thing to check |
|---|---|
| The last prompt position has a gradient | [Which token does that row predict?](00-autograd-and-token-loss.md#shift-both-the-target-and-its-mask) |
| Success jumps when you allow retries | [Hold the policy fixed and vary the number of draws](01-reinforce.md#what-can-eight-guesses-tell-us) |
| The loss prints zero | [Differentiate it before deciding to skip](02-grpo.md#how-can-a-loss-of-zero-teach-anything) |
| Two replies start identically but get opposite rewards | [Change only the response lengths](02-grpo.md#does-a-shared-first-token-cancel-out) |
| The policy ratio starts far from one | [Compare the first mismatched token](03-real-llm-and-lora.md#what-would-a-broken-replay-look-like) |
| The versions match and replay still fails | [Corrupt the saved log probabilities](04-rollout-and-trainer.md#can-a-fresh-rollout-still-be-wrong) |
| Workers are busy and the Trainer is idle | [Count mixed groups before filtering](05-async-rl.md#why-a-busy-producer-can-starve-the-trainer) |
| Reward looks good but the tool log is empty | [Give the verifier a guessing policy](06-agent-rl.md#can-you-score-without-calling-a-tool) |
| Batches fill and agents get strange replies | [Echo a distinct token to each caller](07-memory-and-batched-generation.md#how-do-you-catch-two-agents-swapping-answers) |
| A stricter lag limit saves no generation calls | [Block generation during a weight update](08-fully-async-agent-rl.md#follow-a-blocked-request-across-a-weight-update) |
| The ready queue looks stuck | [Distinguish a live lease, filtering and cancellation](09-staleness-aware-scheduling.md#debug-an-empty-queue-on-cpu) |
| Mixed groups keep arriving but success stays flat | [Check what the policy can observe](further-reading.md#watch-the-gradients-cancel) |

## Follow one decision through the code

If you have the [three-bit example](../examples/m2_grpo.py) open, put a finger on the middle bit of `1 0 1`. It’s a zero. A different sequence, `0 0 1`, also has a zero there and gets no reward. Would training push that same zero in opposite directions?

| Question | Three bits | Tool-using model |
|---|---|---|
| What has the policy seen? | `1` or `0`, two different prefix states | Prompt, earlier actions and tool replies |
| What did it choose? | Bit 0 from the row for that prefix | One token from a vocabulary |
| What do we keep? | State, chosen bit and its log probability | Actual IDs, action mask and behavior log probabilities |
| When do we get a reward? | After all three bits | After a final answer or the turn limit |
| What can change before replay? | Parameters between update epochs | Parameters between epochs and while other groups wait |

The two zeros come from different rows. A language model shares parameters across prefixes, but the probability we score is still conditional on the particular history. [See the row indices](01-reinforce.md#extend-a-decision-into-a-prefix) or [follow a real token mask](06-agent-rl.md).

## Code map

| Lesson | Milestone and question | Start in | Check with |
|---|---|---|---|
| [00](00-autograd-and-token-loss.md) | M0.1 · Which derivative accumulates? | [m0_1_autograd.py](../examples/m0_1_autograd.py) | [test_autograd.py](../tests/test_autograd.py) |
| [00](00-autograd-and-token-loss.md) | M0.2 · Who changes the parameters? | [linear.py](../src/mini_rl/linear.py) | [test_linear.py](../tests/test_linear.py) |
| [00](00-autograd-and-token-loss.md) | M0.3 · Which position predicts a token? | [logprobs.py](../src/mini_rl/logprobs.py) | [test_logprobs.py](../tests/test_logprobs.py) |
| [01](01-reinforce.md) | M1.1 · Can we learn from discrete choices? | [bandit.py](../src/mini_rl/bandit.py), [losses.py](../src/mini_rl/losses.py) | [test_reinforce.py](../tests/test_reinforce.py) |
| [01](01-reinforce.md) | M1.2 · What should count as better? | [advantages.py](../src/mini_rl/advantages.py), [sequence.py](../src/mini_rl/sequence.py) | [test_advantages.py](../tests/test_advantages.py), [test_grpo.py](../tests/test_grpo.py) |
| [02](02-grpo.md) | M2 · When does clipping stop helping? | [grpo.py](../src/mini_rl/grpo.py) | [test_grpo.py](../tests/test_grpo.py) |
| [03](03-real-llm-and-lora.md) | M3 · Can we score a sampled answer again? | [llm.py](../src/mini_rl/llm.py), [math_env.py](../src/mini_rl/math_env.py) | [test_llm.py](../tests/test_llm.py) |
| [04](04-rollout-and-trainer.md) | M4.1 · What crosses between replicas? | [weights.py](../src/mini_rl/weights.py), [workers.py](../src/mini_rl/workers.py) | [test_workers.py](../tests/test_workers.py) |
| [04](04-rollout-and-trainer.md) | M4.2 · What crosses a process boundary? | [ipc.py](../src/mini_rl/ipc.py), [services.py](../src/mini_rl/services.py) | [test_ipc.py](../tests/test_ipc.py) |
| [04](04-rollout-and-trainer.md) | M4.3 · How do slow workers affect ordering? | [pool.py](../src/mini_rl/pool.py) | [test_pool.py](../tests/test_pool.py), [test_workers.py](../tests/test_workers.py) |
| [05](05-async-rl.md) | M5.1 · Can we prepare the next batch early? | [async_pipeline.py](../src/mini_rl/async_pipeline.py) | [test_async_pipeline.py](../tests/test_async_pipeline.py) |
| [05](05-async-rl.md) | M5.2 · When should a producer stop? | [fully_async.py](../src/mini_rl/fully_async.py) | [test_fully_async.py](../tests/test_fully_async.py) |
| [06](06-agent-rl.md) | M6.1 · Who decides success? | [agent.py](../src/mini_rl/agent.py), [lookup_env.py](../src/mini_rl/lookup_env.py) | [test_agent.py](../tests/test_agent.py) |
| [06](06-agent-rl.md) | M6.2 · Which tokens belong to the agent? | [agent_llm.py](../src/mini_rl/agent_llm.py), [agent_training.py](../src/mini_rl/agent_training.py) | [test_agent_training.py](../tests/test_agent_training.py) |
| [07](07-memory-and-batched-generation.md) | M6.3 · Can we free activations earlier? | [agent_training.py](../src/mini_rl/agent_training.py) | [test_agent_training.py](../tests/test_agent_training.py) |
| [07](07-memory-and-batched-generation.md) | M6.4 · Which turns can share a forward pass? | [agent_concurrent.py](../src/mini_rl/agent_concurrent.py) | [test_agent_concurrent.py](../tests/test_agent_concurrent.py) |
| [08](08-fully-async-agent-rl.md) | M6.5 · When may weights change? | [agent_async.py](../src/mini_rl/agent_async.py) | [test_agent_async.py](../tests/test_agent_async.py) |
| [09](09-staleness-aware-scheduling.md) | M6.6 · When is more work wasteful? | [agent_control.py](../src/mini_rl/agent_control.py), [agent_async.py](../src/mini_rl/agent_async.py) | [test_agent_control.py](../tests/test_agent_control.py), [test_agent_async.py](../tests/test_agent_async.py) |

The lessons describe the current checkout at `m6.6`. Earlier tags capture intermediate APIs. For example, the [M6.5 → M6.6 diff](https://github.com/shenli/mini-rl/compare/m6.5...m6.6) adds admission and cancellation to the same driver. The [roadmap](../README.md#milestone-roadmap) links the corresponding entry points.

## Vocabulary at a glance

- A **policy** maps context to a distribution over actions. A **checkpoint** stores model state. An **adapter** changes part of that model. Optimizer state includes training history such as Adam's moments and stays with the Trainer.
- A **rollout** samples actions. A **trajectory** records one episode. A **reward** scores the outcome. An **advantage** compares that score to a baseline. **GRPO** uses other samples of the same task for that comparison.
- A **behavior policy** produced the stored actions. **Replay** scores them under the current policy. **Lag** counts version changes since sampling. Two versions one step apart can differ by very different amounts in probability space.
- A **group** supplies the comparison set. A **training batch** supplies an update. A **micro-batch** fits one forward/backward pass. An **inference batch** shares a generation call. [See all five concurrency and batch units](architecture.md#units-of-work).
