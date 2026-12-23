# 08 · Which agents can share a generation call?

[All lessons](README.md) · [Previous · Memory and batched generation](07-memory-and-batched-generation.md)

One lookup finishes quickly and another stalls. Waiting for all four agents in the first group before starting the second leaves the generation batch nearly empty. How can we mix requests while keeping each reward comparison intact?

## M6.5 · One process, two policies, one generation queue

[m6_5_async_agent_rl.py](../examples/m6_5_async_agent_rl.py) loads a Trainer model and a rollout model, then copies the Trainer adapter at v0. The main thread runs `train_groups`. A coordinator thread in [agent_async.py](../src/mini_rl/agent_async.py) manages groups. An executor runs episodes, with at most `max_active_groups × group_size` workers. A single scheduler thread owns rollout generation in [agent_concurrent.py](../src/mini_rl/agent_concurrent.py). The two devices can be specified independently. Threads on one GPU still contend for compute and memory.

![Requests for different turns and groups share a single generation call and return through their own futures.](assets/shared-batching.svg)

Imagine four requests arriving together, A1 on turn 3, B1 and B2 on turn 1 and A4 on turn 2. They can fill a batch of four. The backend only needs prefixes and a way to return results. It never normalizes rewards. Group A still waits for A1 through A4. [test_agent_async.py](../tests/test_agent_async.py) demonstrates cross-group execution with two groups of two and a peak batch size of four.

## Reserve a place for every result

`FullyAsyncAgentRuntime` combines the producer/consumer idea from M5.2 with M6.4's turn scheduler. Follow one group through the coordinator.

1. With no pending sync, take a task from the source and reserve a group slot. Keep `ready + active ≤ buffer_capacity` and `active ≤ max_active_groups`. At capacity eight, three ready and four active leave space for one more, but only if the active limit permits.
2. An `InFlightAgentGroup` stores a version and one future per episode. Each worker returns a `TokenTrajectory`. Completion callbacks wake the coordinator, which checks all futures under the condition lock.
3. Reap complete results as a `VersionedAgentGroup`. During close they count as shutdown drops. Otherwise reject excessive lag, then optionally filter equal rewards, then enqueue survivors. A full ready queue cannot prevent a pending weight install once active work drains.
4. `take_batch` prunes stale groups and waits for complete groups, a failure, exhaustion or timeout. `AsyncAgentStats` exposes the counts. A short final batch is never substituted for the requested size.

## Train while the previous version drains

Suppose the Trainer is at v9, the maximum lag is one and the ready queue contains v8 and v9 groups. Taking both is legal. Their lags are one and zero. Each trajectory stays with its own sampled action probabilities. Combining groups in the update does not splice versions inside a trajectory.

`train_groups` skips equal-reward groups, normalizes each remaining group independently and accumulates

```python
loss = (
    micro_loss
    * plan.loss_weight
    / num_groups
)
```

Here `num_groups` counts **informative** groups. For two groups of four, a single trajectory carries weight 1/8 if both groups are informative and 1/4 if only its group is. Compare [M4's denominator](04-rollout-and-trainer.md). Each successful epoch ends with one optimizer step. The driver advances once after all epochs, or acknowledges a skip without changing the version.

![While v0 episodes finish, Trainer publishes v1 and v2. The pending slot keeps v2, which installs only after the active count reaches zero.](assets/drain-and-sync.svg)

`capture_adapter` creates a complete CPU `WeightSnapshot`. `publish_weights` advances the Trainer version and replaces the pending snapshot. This mailbox needs only one slot because each snapshot stands alone. Admission pauses. Existing v0 groups can finish all turns while the Trainer consumes eligible buffered groups. A second publication can replace pending v1 with v2 before installation starts.

When active groups reach zero, the coordinator takes the pending snapshot under the lock, applies it outside the lock and records the installed version on return. Only the coordinator admits groups, so none start in the middle. A later publication during the installation waits in the mailbox. Close discards pending work and ready groups, drains active groups and joins the threads. See the [reference](architecture.md) for accounting and the M6.6 cancellation caveat.

### Follow a blocked request across a weight update

In [the drain test](../tests/test_agent_async.py#L213-L290), two episodes make three requests each. The fake backend stops during v0 generation. The Trainer publishes v1. Predict the list of versions the backend will record if we now unblock it.

```text
request         1  2  3  4  5  6    7  8  9 10 11 12
model version   0  0  0  0  0  0    1  1  1  1  1  1
```

Both lag settings in the test give this same trace. With limit one the Trainer takes the old group and then the new group. With limit zero the runtime discards the old group and the Trainer gets only the new one. Tightening the lag check saved **zero generation requests** here. This is the reason to look beyond a freshness check at consumption.

### Can completion order change the training data?

Imagine three groups at v0 with a lag limit of zero. Two short groups finish first and supply the Trainer’s entire batch. Their rewards are mixed, so the Trainer publishes v1. The last group finishes one tool call later. Its answers might be excellent, yet the runtime drops the group as stale.

Change one detail. Suppose both short groups have uniform rewards, filtering is off and the Trainer skips the update. The slow group is still eligible at v0. Its fate depended on **the rewards in two other groups**.

The example illustrates a possible ordering. The historical runs did not measure this bias. To investigate it, compare completion times and action counts for consumed and stale groups at the same sampling version. The [summary counters](benchmarks.md#how-to-read-the-asynchronous-counters) cannot reconstruct that joint distribution.

## Run without the later controls

```bash
uv run pytest -q tests/test_agent_async.py
uv run python examples/m6_5_async_agent_rl.py \
  --train-device cuda:0 --rollout-device cuda:0 --steps 3 \
  --group-size 4 --groups-per-step 2 --max-active-groups 4 \
  --buffer-capacity 8 --max-policy-lag 1 --rollout-batch-size 4 \
  --micro-batch-size 1 --no-dynamic-filter
```

The driver prints each batch's versions and the installed version at observation time. A 5 ms collection window can coexist with seconds of queue wait behind earlier calls. Installation time excludes the preceding drain. Neither host measurement establishes GPU utilization.

## Read the A–G experiments

In the [sensitivity tables](benchmarks.md#m65-scheduler-sensitivity), B adds a mock delay to A but happened to finish earlier. C doubles active groups and capacity, increasing stale work. D tightens lag to zero and rejects even more. E changes both difficulty and filtering. F raises C's inference cap and fills larger batches while losing more groups to staleness. G relaxes C's lag and consumes many long, low-reward trajectories. It wins on token rate without establishing a shorter time to any target quality.

**Check yourself** — Can the queue have spare memory while almost everything in it will expire? Yes. Capacity bounds storage. The last lesson asks how far ahead to speculate.

[Next · Staleness-aware scheduling](09-staleness-aware-scheduling.md)
