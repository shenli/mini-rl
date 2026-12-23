# Agent runtime reference

[Course map](README.md) · [Async scheduling](08-fully-async-agent-rl.md) · [Cancellation](09-staleness-aware-scheduling.md) · [Metrics](benchmarks.md)

The [asynchronous agent driver](../examples/m6_5_async_agent_rl.py) can limit how many groups start and cancel stale groups independently. One Python process holds two independently loaded policies. The main thread owns the Trainer and optimizer. The coordinator owns admission and installation. An episode pool owns agent sessions. One inference thread executes the rollout model. Independent `--train-device` and `--rollout-device` settings allow separate placement. Choosing the same device means shared memory pressure and contention, with no guarantee of concurrent kernels.

![Task source, coordinator, episode and tool boundaries, shared rollout model, complete groups, ready buffer, Trainer and version feedback.](assets/final-runtime.svg)

## Units of work

For G = 4, K = 2, four active groups and an inference cap of four, the following quantities can coexist.

| Unit | Count in this example | What it controls |
|---|---|---|
| Rollout group | 4 trajectories on one task | Population for reward normalization |
| Training batch | 2 complete groups, 8 trajectories | Input to one logical update, possibly skipped |
| Training micro-batch | 1 trajectory here | One forward/backward, local padding width |
| Inference batch | Up to 4 requests | One complete generation invocation, mixed groups and turns allowed |
| Active trajectories | Up to 16 episode workers | Concurrency including waiting on tools and queued generation |

Default final CLI limits are G = 4, K = 2, four active groups, eight buffer slots, lag one, inference cap four, wait window 5 ms and micro-batch one. Two update epochs, six turns, 96 new tokens per turn, values 1–9 and 10 training iterations are defaults. The source offers up to 500 groups. The driver waits up to 120 s per take (`take_batch` itself defaults to 60 s). Filtering, admission budgeting, cancellation and simulated delay are off by default.

## Ownership

The Trainer runs on the main thread. On the rollout side, three kinds of workers share one process. A group can occupy several episode threads while just one scheduler calls the model.

![The rollout coordinator tracks groups, episode workers run agent sessions and one inference scheduler batches turn requests.](assets/rollout-ownership.svg)

| Component | Contract and owner |
|---|---|
| Task source | A lazy `Iterable[Task]`, consumed by the coordinator under its condition lock. The driver uses `make_task` from [m6_2_agent_grpo.py](../examples/m6_2_agent_grpo.py). |
| Task, environment, verifier | [agent.py](../src/mini_rl/agent.py) defines protocols. [lookup_env.py](../src/mini_rl/lookup_env.py) supplies the task with immutable records, a separate mutable KV session per episode and a shared verifier. |
| Policy | One `RecordingPolicy` per episode appends only new context and exact sampled IDs. `TokenBackend` handles encode, decode, an end ID and sampling in [agent_llm.py](../src/mini_rl/agent_llm.py). |
| Scheduler | [agent_concurrent.py](../src/mini_rl/agent_concurrent.py) adapts a `BatchTokenBackend` to a queue of individual requests. `CancellableTokenBackend` forwards the group's signal. A tokenizer lock serializes encode/decode. A state lock orders enqueue and close. |
| Runtime | `FullyAsyncAgentRuntime` in [agent_async.py](../src/mini_rl/agent_async.py) owns the active dictionary, ready deque, pending slot, counters and coordinator thread. [agent_control.py](../src/mini_rl/agent_control.py) defines the budget and cancellation primitives. |
| Trainer | The driver function `train_groups` uses [agent_training.py](../src/mini_rl/agent_training.py). Only this model receives optimizer steps. No separate Trainer process or `workers.Trainer` participates here. |
| Weight mailbox | `capture_adapter` clones PEFT state to CPU. `publish_weights` replaces the single pending snapshot. The coordinator invokes `apply_adapter` on the rollout copy. |

## Tensor dictionary

Let Q be the request count, P the largest prefix width, R the generated width, V vocabulary size, B the current training slice size, T its padded width and N its sampled action count. Host timestamps are floating-point `time.perf_counter()` seconds, meaningful for intervals in this process.

| Record and lifetime | Representation and provenance |
|---|---|
| `GenerationRequest` until result | Host tuple of integer prefix IDs, submission time, `Future[TokenGeneration]` and optional cancellation token. No reward or group normalization enters inference. |
| `HuggingFaceBackend.sample_batch` | Rollout device, left-padded int64 IDs and attention `[Q,P]`. Generated sequences `[Q,P+R]` and R score tensors `[Q,V]`. Convert scores to FP32 before log-softmax and gather. |
| `TokenGeneration` per turn | CPU tuples of sampled integer IDs and Python float log probabilities from the same generation steps, trimmed through first sampled EOS. |
| `Trajectory` and `TokenTrajectory` per episode | Host prompt, turns, reward and truncation flag plus equal-length tuples of IDs, bool action flags and float old scores in **unshifted** coordinates. Context scores are zero. First token must be context. |
| `InFlightAgentGroup` until reaped | Integer group ID, installed policy version at admission, host submission time, G episode futures and one group token. |
| `VersionedAgentGroup` through consumption | ID, sampling version, tuple of G completed token trajectories and seconds from submission to reaping. Rewards and action counts are derived. |
| `AgentRolloutBatch` per micro-batch | Right-padded CPU int64 `input_ids`, bool `attention_mask` and `action_mask`, FP32 `old_logprobs`, all `[B,T]`. FP32 `rewards` is `[B]`. `.to(device)` transfers all five to the Trainer. |
| Replay and loss | Model logits `[B,T,V]` on training device. Shifted bool mask `[B,T−1]` selects FP32 action rows `[N,V]`. Gathered new and old log probabilities, ratios and expanded advantages are `[N]`. Return scalar loss and detached ratios. |
| `WeightSnapshot` until installed or superseded | Increasing integer version and `state_dict` of detached, independently cloned CPU adapter tensors preserving source shapes and dtypes. No gradients, optimizer moments or live inference cache. |
| `AsyncAgentStats` and `BatchSchedulerStats` | Host counter snapshots. `stats()` acquires the runtime condition. `inference_stats()` may be `None` until scheduler teardown. Read it after `close()` for final values. |

For one illustrative padded row, the two target IDs 31 and 32 were sampled. ID 80 was supplied by a tool.

```text
input index         0    1    2    3    4    5
input_ids          10   11   31   80   32    0
attention_mask      1    1    1    1    1    0
action_mask         0    0    1    0    1    0
old_logprobs        0    0  −.2    0  −.4    0
predicting logit    —    0    1    2    3    4
shifted selection   —    0    1    0    1    0
```

Logits 1 and 3 supply the numerators. Select the denominators at token indices 2 and 4. Old scores originate outside autograd through Python floats and collation. The agent loss relies on that input contract and explicitly detaches advantages. The tool output influences the second action through the prefix. See [the multi-turn test trace](06-agent-rl.md).

## State transitions

### Produce

1. The driver installs v0 before starting the runtime. Under `_cv` the coordinator reaps completed groups, checks closing and pending state, then admits only if the source and limits permit. `reserved = ready + active ≤ buffer_capacity`. Active groups also obey `max_active_groups`.
2. Each worker creates an environment and a recorder. It samples, parses, appends tool feedback as needed, verifies and closes. The scheduler uses a FIFO queue with a collection deadline after the first dequeue. The group limit bounds the number of producers. The request queue itself has no explicit capacity.
3. Future callbacks notify the condition. The coordinator rechecks for already-complete groups before waiting. Complete results transition **active → generated → shutdown dropped, stale, filtered or ready**, in that priority order. Filtering requires the option and equal rewards. Ready groups can later become stale, be taken, or be dropped on close.
4. With cancellation enabled, publication signals expired unfinished groups. **Active → cancelling → cancelled** holds the slot until every episode future settles and at least one reports `RolloutCancelled`. A mere signal does not decide the outcome. Unexpected episode failures surface through the coordinator error and chained exceptions on take or publication.

### Consume and install

1. `take_batch` checks errors, close, lease and lag under `_cv`. It transfers K ready groups atomically, counts them as consumed and, when budgeting is enabled, charges K training credits. It waits in a predicate loop or raises `TaskSourceExhausted` or `TimeoutError`. The driver reports either and exits the training loop.
2. Compute advantages over each full informative group, slice and right-pad, replay with cache disabled, and average valid losses within trajectory then across trajectories. Multiply each micro-loss by `slice_size / G / informative_group_count`. Clear gradients each epoch, accumulate, clip norm to 1 and step once. If no group qualifies, call `finish_batch_without_update`.
3. After learning, increment once and publish a full snapshot. Publication prunes stale ready entries, optionally signals active groups and clears training credits. The version bound applies at consumption. Within one batch v8 and v9 groups can coexist at Trainer v9 with limit one.
4. A pending snapshot pauses admission. When the active dictionary empties, the coordinator takes the latest pending snapshot, installs outside `_cv` and records the installed version under `_cv`. Ready entries need not drain. New publications can replace a pending snapshot, though they cannot replace one already being applied.

**Synchronization limit.** The intended invariant is no mutation during rollout inference. The coordinator observes episode futures. A [post-enqueue cancellation race](09-staleness-aware-scheduling.md#the-post-enqueue-window) can let those settle before a launched backend call returns. Treat the barrier as conditional on callers waiting for launched requests.

## Accounting

`close()` stops admission, drops pending and ready entries, waits for active groups and joins the coordinator. The executor exits before the batching scheduler. Close itself does not preempt a blocking tool. On a normal run the group counts satisfy

```text
admitted  = generated + cancelled + in_flight
generated = consumed + filtered + stale_dropped + shutdown_dropped + ready
```

After a normal drain, ready and in-flight counts are zero. The Trainer lease belongs to already-consumed groups and is never counted twice. The driver asserts the settled identities. They do not measure GPU work or establish race freedom. See [test_agent_async.py](../tests/test_agent_async.py), [test_agent_control.py](../tests/test_agent_control.py) and [test_agent_concurrent.py](../tests/test_agent_concurrent.py).

## Earlier boundaries

M3 shares one policy. M4.1 uses two local models. M4.2–M5 use spawned services and [weights.py](../src/mini_rl/weights.py) with a distinct `WeightSnapshot.tensors` contract. M5.1 has a single prefetched batch. M5.2 uses [fully_async.py](../src/mini_rl/fully_async.py) with synchronous pool drain and default filtering. M6.1 is scripted. M6.2–M6.4 train a single model and, when concurrent, scope the generation queue to one group. The [course map](README.md) links each driver and test.
