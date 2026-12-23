# 09 · When should an agent stop working?

[All lessons](README.md) · [Previous · Fully asynchronous agent RL](08-fully-async-agent-rl.md)

A Trainer consumes two groups per update. It accepts data at most one version old. Starting eight groups at v0 may fit easily in memory, yet after two successful updates any remaining v0 group is too old. The scheduler needs a reason to wait even when the queue is nearly empty.

## M6.6 · Count the chances to train on a group

`--staleness-aware` in [m6_5_async_agent_rl.py](../examples/m6_5_async_agent_rl.py) passes the training batch size to `AdmissionBudget` in [agent_control.py](../src/mini_rl/agent_control.py). Write K for groups per step, L for maximum lag and d for `trainer_version − rollout_version`.

Where does the extra one in the budget come from? Imagine leaving the rollout model at v0 and counting how many times we could still take data from it. Assume each batch teaches us something, so each advances the Trainer once.

| Trainer at take | Lag of a v0 group | Can we take it if L = 1? | Cumulative v0 groups we could use at K = 2 |
|---|---:|---|---:|
| v0 | 0 | Yes | 2 |
| v1 | 1 | Yes | 4 |
| v2 | 2 | No | 4 |

The first batch is eligible **right now**. Count the integers from d through L inclusive and you get `L − d + 1` opportunities, or zero if we’re already too late. Multiply by K.

```text
B = K × max(0, L − d + 1)
```

At K = 2 and L = 1, equal versions allow four groups, two for now and two after the next update. At d = 1 the limit is two. At d = 2 it is zero. Negative lag raises an error. This calculation uses the **installed** version for prospective work. Consumption checks each actual group's sampling version.

```python
outstanding = ready + active + training
return outstanding < self.limit(
    trainer_version,
    rollout_version,
)
```

This is an admission heuristic. It assumes future updates will advance the version. Skipped updates extend the useful lifetime. A pending installation stops admission independently of the budget. A reduced limit cannot recall work already accepted. Buffer capacity and the active-group cap remain separate checks.

## A taken batch still spends credits

![With a budget of four, taking two ready groups transfers both credits to training. Two active groups plus two leased groups still fill the budget.](assets/admission-lease.svg)

Imagine two ready groups and two active. Without a lease, popping the two ready groups would let the coordinator admit two more v0 groups **while the Trainer is updating**. After publication only two v0 groups could fit the remaining consumption opportunity. The race starts when a physical queue slot is mistaken for a new opportunity to learn.

In [agent_async.py](../src/mini_rl/agent_async.py), `take_batch` pops ready groups and sets `_training_groups` under the same condition lock. Reserved storage falls from four to two. Outstanding work stays at four. This lease is an in-process count with no expiry.

- On learning, `publish_weights` advances the version, replaces pending weights, prunes stale ready groups, signals eligible active cancellations and releases the lease. Admission still waits for synchronization.
- On a skip, `finish_batch_without_update` releases credits and wakes waiters at the same version. Without acknowledgement a full budget could prevent the very work the Trainer needs next. A second take fails immediately while a lease is live. A different batch size is rejected when budgeting is enabled.
- With admission disabled there is no lease. Skip acknowledgement is a no-op. Filtered groups never reach the Trainer and release their own slots.

## React to definite expiry

`--cancel-stale` is independent. On publication, unfinished groups with lag **strictly greater** than the limit receive a signal through one shared `CancellationToken` backed by an Event. At L = 1 a v0 group survives v1 and becomes cancellable at v2.

![Running groups may complete or receive cancellation. The coordinator retains a cancelling group's slot until every episode future settles.](assets/cancellation-state.svg)

`rollout_episode` in [agent.py](../src/mini_rl/agent.py) checks around reset, generation, tool execution and verification. It closes the environment in `finally`. The scheduler in [agent_concurrent.py](../src/mini_rl/agent_concurrent.py) removes signalled requests before launch and resolves their futures with `RolloutCancelled`. A running model call or blocking tool cannot be interrupted by setting a Python Event.

The coordinator retains each active group until **every episode future** settles. `collect_group_results` discards the entire group if any episode raised `RolloutCancelled`. Recording a zero reward instead would change the other advantages. An ordinary exception from another episode still propagates. If all episodes return normally despite a late signal, the complete group goes through the ordinary stale or shutdown checks.

## Test the ordering with Events

![Trainer publishes v1 while a fake v0 generation is blocked. In the tested waiting path, coordinator installation follows backend release and episode settlement.](assets/cancellation-sync-race.svg)

In [the blocked-generation test](../tests/test_agent_async.py), `BlockingCancellationBackend` signals `started` and waits on `release`. The test sets lag zero, publishes v1 and checks that `synced` is clear and one slot remains reserved. A `finally` block releases the fake. The next consumed group uses v1. This tests the normal path where episode workers wait on their generation futures.

### The post-enqueue window

There is a narrower interleaving in [`BatchingTokenBackend.sample`](../src/mini_rl/agent_concurrent.py#L210-L218). After enqueueing, the caller checks cancellation **before** waiting on `future.result()`. The scheduler may already have launched the request. If cancellation arrives during that gap, the episode can exit without waiting for that call.

A local diagnostic paused both episode threads at that checkpoint, let the fake backend block inside v0 generation, published v1 at lag zero and resumed the callers. The coordinator observed settled episodes and installed v1 before the fake backend was released. Thus the intended drain barrier checks episode futures and can miss outstanding inference in this ordering. The test above covers a different ordering. This is a known limitation of the current implementation, observed with a controlled fake.

[test_agent_control.py](../tests/test_agent_control.py) also checks a request with the optional token omitted, lease rejection on a second take, skip release and publication release. These checks caught two regressions during development. Older callers needed a default for the cancellation token. A second take had to fail while the first lease was still live. To reproduce the second case, attempt another take before acknowledging a skip. [test_agent_async.py](../tests/test_agent_async.py) tests exhaustion when every group filters out and propagation of backend failures.

## Debug an empty queue on CPU

A Trainer asks for work. The ready queue is empty. Is the next move to add workers, wake the coordinator or stop waiting? These three tests can all reach that observation for different reasons.

```bash
uv run pytest -q \
  tests/test_agent_control.py::test_training_lease_holds_admission_credits \
  tests/test_agent_async.py::test_dynamic_filter_exhausts_source \
  tests/test_agent_async.py::test_cancel_stale_group_before_weight_sync
```

| What else do you see? | What happened? | What allows progress? |
|---|---|---|
| Two training groups, zero in flight, budget two | The [Trainer holds both credits](../tests/test_agent_control.py#L236-L284). A second take raises immediately. | Finish the first batch. The test acknowledges a skip and sees two more groups admitted. |
| Two generated, two filtered, source exhausted | [Every group had uniform rewards](../tests/test_agent_async.py#L366-L393). | The caller gets `TaskSourceExhausted`. A larger queue would also be empty. |
| One group in flight, one slot reserved, v1 pending | [Old generation is blocked](../tests/test_agent_async.py#L459-L529). | The test releases the backend, the cancelled group settles and the next group uses v1. |

For a live incident, capture the version numbers, group counters and pending work together. A queue depth of zero by itself cannot distinguish these cases.

## Run the controls

```bash
uv run pytest -q tests/test_agent_control.py tests/test_agent_async.py tests/test_agent_concurrent.py
uv run python examples/m6_5_async_agent_rl.py --train-device cuda:0 --rollout-device cuda:0 \
  --steps 2 --groups-per-step 2 --group-size 4 --max-active-groups 8 \
  --buffer-capacity 16 --max-policy-lag 1 --staleness-aware --cancel-stale
```

Two steps can finish without a single cancellation. A skip does not advance the policy. A cancelled group can also have already spent most of its compute.

## What the four runs tell us

Open the [four-way results](benchmarks.md#m66-four-scheduling-policies). With both switches off, the runtime never filled its buffer yet discarded stale work. Cancellation alone abandoned 22 groups, some after inference had already started. With both controls, admission kept work fresh enough that no cancellations were recorded. The runs consumed different numbers of action tokens, so the shorter time with both controls cannot establish a cancellation speedup.

Try choosing a winner with just one column visible. If you look at requests per inference batch, you pick Cancel. If you look at consumed actions per second, you pick Admission. If you look at elapsed time for 20 consumed groups, you pick Both. Which model learned to solve unseen tasks fastest? None of those columns can tell us.

That brings us back to [the three-bit experiment](../README.md#quick-start). There we could multiply three probabilities and tell exactly how good the policy was. For the agent we’d need a held-out set of tasks, a success criterion and repeated evaluations over training time. Keeping those measurements separate from the training queue matters because filtering changes which problems we see there.

This is the end of the implemented series. Partial rollout pause and resume, mixed-policy actions within an episode, safe cache replacement across policy changes, continuous batching and distributed multi-GPU training remain outside this runtime.

[Next · What would convince you the agent learned?](further-reading.md)

[Review the runtime](architecture.md) · [Reproduce the experiments](benchmarks.md)
