# mini-rl

**Build a reinforcement learning system from scratch in PyTorch.**

Can a model learn to write `1 0 1` if all you tell it is whether it got the
whole sequence right? The [three-bit model](examples/m2_grpo.py) has
14 parameters. It runs on a CPU, and you can calculate its exact chance of
success by multiplying three probabilities.

Now replace the three bits with a conversation. A language model looks up
two hidden numbers, adds them and gets the same one-bit feedback. While
it waits for the second lookup, the training loop updates the weights.
Can we still learn from its answer? How many more agents should we start?

mini-rl builds the training loop and asynchronous runtime in Python, one
experiment at a time. You can follow [the policy gradient](docs/01-reinforce.md)
through [group relative policy optimization (GRPO)](docs/02-grpo.md) into
[the scheduler](docs/08-fully-async-agent-rl.md). PyTorch computes gradients,
Transformers runs Qwen, and PEFT provides the trainable LoRA adapters.

[Quick start](#quick-start) · [Introduction to RL](docs/intro-to-rl.md) · [Tutorials](docs/README.md) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md)

## Three single-GPU experiments

In two runs, the Trainer used 20 groups of four attempts each. One run
started **49 groups** to get those 20. The other limited how far ahead agents
could work using the age of the model weights. It started just **22**. The share used rose from **40.82% to 90.91%**.

![Admission raised consumed action tokens/s from 73.14 to 129.77. Size-one micro-batches cut peak allocated memory from 9,980.3 to 6,262.5 MiB. Concurrent batched rollout raised action tokens/s from 82.15 to 161.32.](docs/assets/benchmark-highlights.svg)

- [Staleness-aware admission](#how-much-generated-work-reaches-training) delivered
  **1.77× as many action tokens per second** to the Trainer, up from 73.14 to
  129.77. Stale groups fell from 18 to zero. Cancellation was off in both runs.
- [Micro-batching](docs/benchmarks.md#m63-training-memory) cut peak allocated
  training memory by **37.3%**. Processing the same four attempts one at a time
  instead of two at a time reduced padding and freed activations sooner.
- [Concurrent rollout](docs/benchmarks.md#m64-concurrent-generation) reached
  **1.96× the sequential action-token rate**. Four agents shared a generation
  queue, so 134 turn requests took just 39 batched generation calls.

These historical comparisons used one run per setting on a 16 GB GPU.
The model and task stayed fixed within each pair. Sampled answers could differ.
The ratios measure different stages and don’t compound. These runs didn’t
measure learning on held-out tasks.
[See the data and reproduction commands](docs/benchmarks.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run the following commands.
The checkout selects [Python 3.12](.python-version). Skip the first two lines
if you already have the repository.

```bash
git clone https://github.com/shenli/mini-rl.git
cd mini-rl
uv sync
uv run python examples/m2_grpo.py
```

No GPU or model download needed. Here are selected lines from a local CPU run
with the [example’s](examples/m2_grpo.py) seed of 42.

```text
rollout_step=  0, reward=0.0781
rollout_step= 30, reward=0.8281
rollout_step= 60, reward=0.9688
rollout_step= 90, reward=1.0000
rollout_step=150, reward=0.9844
Success probability: 0.9967341423034668
```

Why did the score go down after it hit 1? Each rollout line reports the
fraction of **64 tries** that worked. At step 90 all 64 did. At step 150 one missed.
A perfect sample can come from a policy that still makes occasional mistakes.
The last line answers a different question. It reads the trained model and
computes the probability of getting the **next** try right.

Open [`PrefixPolicy`](src/mini_rl/sequence.py). There’s one row for the empty
prefix, two for the possible first bits and four for the possible first two
bits. Each row has two scores. That’s `(1 + 2 + 4) × 2 = 14` trainable numbers.
[Lesson 01](docs/01-reinforce.md#extend-a-decision-into-a-prefix) walks through
the three rows that matter for `1 0 1`.

Try [scoring each decision in a losing game](docs/intro-to-rl.md). Two of
the three choices improved the odds of winning. The model still got zero points.

### What changes when the model can call a tool?

```bash
uv run python examples/m6_1_agent_rollout.py
uv run pytest -q
```

Read the first two attempts in the [scripted demo](examples/m6_1_agent_rollout.py).
Both learn that an apple is worth 17. One asks for the banana and gets 25.
The other immediately answers 17. The verifier gives them 1 and 0 respectively.
The script makes this mistake on purpose so you can see exactly where the
attempts diverge. [Lesson 06](docs/06-agent-rl.md) shows which of those tokens
we can train on.

The CPU suite uses small tensors, local processes and fake backends.
All 118 tests passed on macOS with Python 3.12.13.

## Try breaking an assumption

These experiments run on a CPU without downloading model weights. For more examples,
[start with a symptom](docs/README.md#start-with-a-symptom).

- **[Does a perfect score mean training is working?](docs/02-grpo.md#when-does-success-stop-teaching-us)**
  In the last 100 groups of a seeded three-bit run, 312 of 400 optimizer
  calls came from all-correct groups. Why did those calls change nothing?
- **[Did the agent actually use its tools?](docs/06-agent-rl.md#can-you-score-without-calling-a-tool)**
  Two scripts each got 32 answers right without a single lookup. Only one
  produced groups with both successes and failures.
- **[Why is the queue empty?](docs/09-staleness-aware-scheduling.md#debug-an-empty-queue-on-cpu)**
  Reproduce three cases where adding workers won’t get the Trainer another batch.

## Train a tool-using language model

The remaining examples can download `Qwen/Qwen2.5-0.5B-Instruct` and its tokenizer
on first use. Allow for the model, saved forward activations and vocabulary
logits. Start with one trajectory per training micro-batch.

```bash
uv run python examples/m6_2_agent_grpo.py \
  --device cpu --group-size 4 --micro-batch-size 1 \
  --max-turns 4 --max-new-tokens 64 --steps 1
```

On a Mac, use `--device mps` if supported or stay on CPU. On Ubuntu with a
CUDA-enabled PyTorch build, use `--device cuda:0`. The agent loader requests
BF16 on CUDA when PyTorch reports support and FP32 otherwise. Larger checkpoints
and longer turns can exhaust memory. CPU generation can be slow.

What if you see `No learning signal, skip update`? Look at `Rewards` first.
Four correct answers and four wrong answers both give the same problem.
There’s no better attempt in the group to learn from. With a mix of successes
and failures, the default two update epochs give two optimizer steps.

## Run the fully asynchronous agent

This CUDA example loads **two independent models**. It limits how many groups
can start and signals agents to stop when their samples get too old for training.
For CPU or MPS, change both device arguments to `cpu` or `mps`.
Increase `--batch-timeout-s` on slow devices. The script can stop early on a
timeout or exhausted task source.

```bash
uv run python examples/m6_5_async_agent_rl.py \
  --train-device cuda:0 --rollout-device cuda:0 \
  --steps 2 --group-size 4 --groups-per-step 2 \
  --max-active-groups 4 --buffer-capacity 8 --max-policy-lag 1 \
  --micro-batch-size 1 --rollout-batch-size 4 \
  --staleness-aware --cancel-stale --no-dynamic-filter
```

Compare `rollout_versions` with the Trainer version **before** each update.
A group keeps its original sampled probabilities. A later model scores those
same actions, even when other groups in the batch used a different version.
See [the known cancellation race](docs/09-staleness-aware-scheduling.md#the-post-enqueue-window)
before experimenting with weight updates during generation.

## How much generated work reaches training?

![One process coordinates independent tool sessions, shared rollout inference, a complete-group buffer and a Trainer that publishes adapter snapshots.](docs/assets/final-runtime.svg)

In this experiment a group contains four attempts at one task. The Trainer
takes two groups at a time.
If it publishes two new policies before it gets to a group, that group is too
old under this experiment’s lag limit of one. With admission control and
cancellation both off, the buffer never filled, yet **18 groups expired**.

![With both switches off, admission only, cancellation only and both on, the Trainer consumed 20 of 49, 22, 45 and 22 admitted groups respectively.](docs/assets/benchmark-m66.svg)

The experiment used two copies of Qwen2.5-0.5B on one GPU and a simulated
one-second wait per tool call. **Admission** limits new groups. **Cancel**
asks in-flight groups to stop once they expire. With both switches on, no
cancellations occurred. That run finished sooner than admission alone,
but it also sampled different trajectories.

Throughput counts sampled actions in groups the Trainer took, even if it
skipped an update because every attempt earned the same reward. Utilization
counts groups, regardless of their length.

[Reproduce the four configurations and inspect every counter](docs/benchmarks.md#m66-four-scheduling-policies)

## Milestone roadmap

Follow the [chapter and test map](docs/README.md) from the beginning or start
at M4 for process boundaries. Links in the middle columns refer to the current
checkout. M0–M3 first appear in the M4.1 commit and have no separate tags.

| Stage | Lesson | Example | Tag |
|---|---|---|---|
| M0 | [Trace a derivative and align next-token targets](docs/00-autograd-and-token-loss.md) | [m0_3_logprobs.py](examples/m0_3_logprobs.py) | — |
| M1 | [Learn a policy from sampled rewards](docs/01-reinforce.md) | [m1_1_bandit.py](examples/m1_1_bandit.py) | — |
| M2 | [Reuse a group with clipped probability ratios](docs/02-grpo.md) | [m2_grpo.py](examples/m2_grpo.py) | — |
| M3 | [Train Qwen adapters on arithmetic](docs/03-real-llm-and-lora.md) | [m3_llm_grpo.py](examples/m3_llm_grpo.py) | — |
| M4.1 | [Separate the model copies](docs/04-rollout-and-trainer.md) | [m4_sync_rl.py](examples/m4_sync_rl.py) | [m4.1](https://github.com/shenli/mini-rl/tree/m4.1) |
| M4.2 | [Move them into processes](docs/04-rollout-and-trainer.md) | [m4_2_multiprocess.py](examples/m4_2_multiprocess.py) | [m4.2](https://github.com/shenli/mini-rl/tree/m4.2) |
| M4.3 | [Dispatch prompts to a pool](docs/04-rollout-and-trainer.md) | [m4_3_worker_pool.py](examples/m4_3_worker_pool.py) | [m4.3](https://github.com/shenli/mini-rl/tree/m4.3) |
| M5.1 | [Overlap one batch with training](docs/05-async-rl.md) | [m5_1_async_rl.py](examples/m5_1_async_rl.py) | [m5.1](https://github.com/shenli/mini-rl/tree/m5.1) |
| M5.2 | [Buffer and filter complete groups](docs/05-async-rl.md) | [m5_2_fully_async_rl.py](examples/m5_2_fully_async_rl.py) | [m5.2](https://github.com/shenli/mini-rl/tree/m5.2) |
| M6.1 | [Run a tool-using agent](docs/06-agent-rl.md) | [m6_1_agent_rollout.py](examples/m6_1_agent_rollout.py) | [m6.1](https://github.com/shenli/mini-rl/tree/m6.1) |
| M6.2 | [Replay only sampled actions for loss](docs/06-agent-rl.md) | [m6_2_agent_grpo.py](examples/m6_2_agent_grpo.py) | [m6.2](https://github.com/shenli/mini-rl/tree/m6.2) |
| M6.3 | [Accumulate gradients within a group](docs/07-memory-and-batched-generation.md) | [m6_2_agent_grpo.py](examples/m6_2_agent_grpo.py) | [m6.3](https://github.com/shenli/mini-rl/tree/m6.3) |
| M6.4 | [Batch turns within one group](docs/07-memory-and-batched-generation.md) | [m6_2_agent_grpo.py](examples/m6_2_agent_grpo.py) | [m6.4](https://github.com/shenli/mini-rl/tree/m6.4) |
| M6.5 | [Batch turns across active groups](docs/08-fully-async-agent-rl.md) | [m6_5_async_agent_rl.py](examples/m6_5_async_agent_rl.py) | [m6.5](https://github.com/shenli/mini-rl/tree/m6.5) |
| M6.6 | [Limit admission and cancel stale work](docs/09-staleness-aware-scheduling.md) | [m6_5_async_agent_rl.py](examples/m6_5_async_agent_rl.py) | [m6.6](https://github.com/shenli/mini-rl/tree/m6.6) |

## Where the pieces live

```text
src/mini_rl/
  linear.py, logprobs.py                      derivatives and token scores
  bandit.py, sequence.py, advantages.py        small policies and baselines
  losses.py, grpo.py, llm.py, math_env.py      objectives and arithmetic
  weights.py, workers.py, services.py          replicas and snapshots
  ipc.py, pool.py                             worker communication
  async_pipeline.py, fully_async.py            asynchronous rollouts
  agent.py, lookup_env.py                      episode and verifier
  agent_llm.py, agent_training.py              token recording and replay
  agent_concurrent.py                          batched generation
  agent_async.py, agent_control.py             coordination and cancellation
examples/                                      runnable milestone drivers
tests/                                         regression and protocol tests
docs/                                          lessons, reference and SVGs
```

## Boundaries

- Real model samples drive the agent training examples. The lookup tool reads
  an in-memory dictionary. The verifier checks the sum and accepts a lucky guess.
  There is no remote tool service, code execution sandbox or durable agent state.
- The worker pool examples use separate processes. The asynchronous agent runs
  in one process with multiple threads and one shared generation scheduler.
  A batch runs through a full generation call.
  There is no continuous batching or distributed multi-GPU trainer.
- Admission uses a version-count heuristic. Cancellation is cooperative.
  There is no adaptive drift bound, mid-generation preemption or partial rollout
  pause and resume.

## Reading and license

In [the closing chapter](docs/further-reading.md), two judges give the model
opposite gradients for the same four answers. Run the experiment, then pick
[a reading path](docs/further-reading.md#where-to-go-next).

The lessons draw on [REINFORCE](https://link.springer.com/article/10.1007/BF00992696),
[PPO](https://arxiv.org/abs/1707.06347), [DeepSeekMath's GRPO](https://arxiv.org/abs/2402.03300)
and [LoRA](https://arxiv.org/abs/2106.09685). The simplified objective here has
no separate critic or reference-model KL penalty.

See [PyTorch](https://docs.pytorch.org/docs/stable/index.html),
[Transformers](https://huggingface.co/docs/transformers/en/index) and
[PEFT](https://huggingface.co/docs/peft/en/index) for the underlying libraries.
Eason Huang's [Building an LLM Inference Engine from Scratch](https://easonhuang.dev/blog/llm_inference_engine)
inspired the step-by-step presentation. For another small model you can
experiment with locally, see Andrej Karpathy’s [nanoGPT](https://github.com/karpathy/nanoGPT).
Lilian Weng’s [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)
and [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
put the learning rule and tool loop in a wider context.

[Apache License 2.0](LICENSE) · [Contributor guidance](AGENTS.md)
