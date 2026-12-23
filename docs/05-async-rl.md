# 05 · How old is the next batch?

[All lessons](README.md) · [Previous · Rollout and Trainer](04-rollout-and-trainer.md)

While the Trainer works on A, idle workers could sample B. They cannot know the weights that training on A will produce. Overlap therefore introduces a new quantity to track.

```text
lag at consumption = trainer_version_before_update − group.policy_version
```

The installed rollout version tells us what a **new** group would use. An already buffered group keeps its own sampling version. If a worker now has v8 and the Trainer takes a v7 group at v8, lag is one. The denominator of each ratio still comes from the sampled v7 action. Its numerator comes from replay at the Trainer. Even a lag-zero batch can become off-policy after its first optimizer step. Version counts only approximate probability drift.

![Shared illustrative time axis comparing synchronous waits, one batch of lookahead and a stream of independently completed groups with publication boundaries.](assets/async-timelines.svg)

## M5.1 · One batch ahead

In [m5_1_async_rl.py](../examples/m5_1_async_rl.py) the parent launches the M4 process services and allows lag one. `run_pipeline` in [async_pipeline.py](../src/mini_rl/async_pipeline.py) synchronizes v0 and collects A. A single executor thread submits collection of B under v0 before the main thread calls `update_groups` on A.

1. A changes the Trainer to v1. Join B, then synchronize the pool to v1.
2. Consume B with lag one. C can now sample at v1.
3. If B produces no losses, keep v1 and skip synchronization. C arrives with lag zero.

The version check in the pipeline is

```python
expected_version = (
    trainer_version
    + int(bool(result.losses))
)
```

A `CollectedBatch` must have one sampling version. `StepStats.wait_next_rollout_time` measures the residual wait after training, while `rollout_time` spans collection. Adding the two phases as if they ran serially would double-count overlap. [test_async_pipeline.py](../tests/test_async_pipeline.py) checks overlap and a skipped update.

Suppose collecting B takes 6 seconds and training A takes 4. On independent resources, starting both together leaves 2 seconds of waiting before sync. Now suppose the same GPU takes 11 seconds to finish both when they compete. The work still overlaps, yet the serial schedule took only 10 seconds. These are illustrative times. Measure elapsed time as well as the overlap.

## M5.2 · Let workers finish independently

A slow B still delays the entire lookahead. In [m5_2_fully_async_rl.py](../examples/m5_2_fully_async_rl.py), `AsyncRolloutRuntime` in [fully_async.py](../src/mini_rl/fully_async.py) starts one producer thread per rollout process client. Each reserves a **group** under a condition lock before calling its worker. A producer can immediately request another task after completion.

| Event at capacity 3 | Buffered | In flight | Can another start? |
|---|---:|---:|---|
| Two workers generating | 1 | 2 | No |
| One finishes a useful group | 2 | 1 | No |
| Trainer takes two | 0 | 1 | Yes, if unpaused |

Reserving before dispatch prevents two simultaneous completions from overflowing the deque. An equal-reward completion can release its reservation immediately through dynamic filtering. This changes the reward distribution seen by training. A task almost always solved or almost always failed can leave the Trainer waiting indefinitely without a limit.

After an update, `sync_weights` pauses admission, waits for all in-flight groups, synchronizes the pool and prunes buffered groups beyond the new lag limit. A retained v7 group and a new v8 group can share a batch at v8. `take_batch` requires the published version and a complete batch. It raises on source exhaustion or timeout. This driver lets those failures surface. [test_fully_async.py](../tests/test_fully_async.py) checks mixed versions, draining, pruning, filtering and worker errors.

Unlike the later agent mailbox, this sync blocks the training loop. A slow generation can delay publication to every worker. Inspect `RuntimeStats` for generated versus consumed response tokens, filtered groups, waits and peak reservations.

### Why a busy producer can starve the Trainer

Take 100 tasks with four attempts each. The dashboard reports 300 successes out of 400. How many groups survive the equal-reward filter?

| Possible distribution | Successes | Groups kept |
|---|---:|---:|
| Every group has three wins and one loss | 300 | 100 |
| 75 groups always win and 25 always lose | 300 | 0 |

The average alone leaves the entire range open. Count mixed groups before filtering. The [three-bit run](02-grpo.md#when-does-success-stop-teaching-us) shows how that count can fall while a policy improves.

Try the smallest version of the second case. [This test](../tests/test_fully_async.py#L332-L362) offers two problems to one fake worker with a buffer capacity of one. Can the worker finish both while the Trainer gets nothing?

```bash
uv run pytest -q tests/test_fully_async.py::test_source_exhausted_after_filtering
```

Yes. Both groups are filtered, so the first releases its slot for the second. At exhaustion, `generated = 2`, `filtered = 2` and `consumed = 0`. A longer timeout or a larger buffer would leave those counts unchanged.

### How can one worker produce a mixed-version batch?

[One test](../tests/test_fully_async.py#L284-L331) uses a single fake worker, three problems and space for two groups. Follow the queue from left to right. The entries are sampling versions.

| Event | Queue immediately after the event | Trainer receives |
|---|---|---|
| Fill both slots at v0 | `[0, 0]` | — |
| Install v1 with lag limit one | `[0, 0]` | — |
| Take just the oldest group | `[0]` | `[0]` |
| Worker fills the freed slot | `[0, 1]` | — |
| Take two groups | `[]` | `[0, 1]` |

The last batch contains two versions even though the worker never ran two models at once. Set the lag limit to zero in this thought experiment. Both v0 groups would disappear at installation, leaving only one problem in the source. No amount of waiting could produce two fresh groups.

## Try a finite workload

```bash
uv run pytest -q tests/test_async_pipeline.py tests/test_fully_async.py
uv run python examples/m5_1_async_rl.py --train-device cpu --rollout-devices cpu --steps 2 --prompts-per-step 1
uv run python examples/m5_2_fully_async_rl.py --steps 2 --groups-per-step 2 \
  --buffer-capacity 4 --max-policy-lag 1 --no-dynamic-filter
```

Both drivers load models. To isolate filtering, replace `--no-dynamic-filter` with `--dynamic-filter` in the second command. To vary difficulty next, keep filtering enabled and add `--min-addend 10 --max-addend 99`. Filtering defaults on here. Watch `filtered` and `buffered` together before increasing the timeout.

We can time the lookahead run. Without a matching measurement for the synchronous pool we can’t calculate a speedup. Even with harder addition, almost 95% of groups in one run were filtered. [See the counts, timing boundaries and reproduction limits](benchmarks.md#m5-overlap-and-filtering).

**Check yourself** — If many tokens are generated while few reach training, would a bigger buffer fix it? Inspect whether groups expire, have equal rewards or are still running. The next task adds another source of variable duration, waiting on tools.

[Next · Agent RL](06-agent-rl.md)
