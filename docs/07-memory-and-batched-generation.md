# 07 · Which batch should get smaller?

[All lessons](README.md) · [Previous · Agent RL](06-agent-rl.md)

Four agents may need hundreds of context tokens and only a few dozen actions each. Training them together pads every row to the longest history. Generating their turns one at a time, however, leaves other agents idle during tool calls. The two bottlenecks call for opposite changes.

## M6.3 · Split backward, preserve the group

The frozen base occupies memory throughout the run. Trainable adapters add gradients and Adam moments, mostly independent of batch size. A training forward also saves intermediate activations needed to differentiate through the frozen network. It materializes vocabulary logits `[B,T,V]`, then selects action rows and converts them to FP32 before log-softmax. A small adapter cannot make a large `[N,V]` allocation free.

![One group of four trajectories processed singly or in pairs. Each backward releases saved activations and adds to gradients before one optimizer step.](assets/microbatch-memory.svg)

In [m6_2_agent_grpo.py](../examples/m6_2_agent_grpo.py) the default micro-batch is the whole group. Follow `normalize_group_rewards` and `plan_micro_batches` in [agent_training.py](../src/mini_rl/agent_training.py) to shrink it safely.

1. Compute one advantage per trajectory over all G rewards, even if the training device will see only one row at once.
2. Clear gradients at the start of the epoch. Collate each contiguous slice to its own maximum width. Use the same slice of the original advantages.
3. Apply the slice's fraction of G and immediately backpropagate.

```python
loss = micro_loss * plan.loss_weight
loss.backward()
```

4. Release the forward outputs. Once all slices have contributed, clip the gradient norm to 1.0 and take one AdamW step. Repeat for the next epoch with unchanged old scores.

For four trajectories split 3 + 1, the weights are 3/4 and 1/4. A simple mean of the two micro-losses would give the last trajectory triple the influence of any other. With two epochs and micro-batch size one, expect eight backward calls and two steps for an informative group. [test_agent_training.py](../tests/test_agent_training.py) compares gradients with a full pass.

For lengths `[100,400,110,390]`, single rows need 1,000 slots. Pairs in that order need `2×400 + 2×390 = 1,580`. Backward normally frees saved graph activations each time while gradients persist. Smaller slices can lose device efficiency, but in the [1.5B memory experiment](benchmarks.md#m63-training-memory) single rows used less memory **and** finished faster. Full-group training failed while selecting action logits.

CUDA allocated memory tracks live tensor allocations. Reserved memory also includes cached allocator blocks. Neither directly equals process memory. Generation has its own attention key/value (KV) cache during a call. This driver starts each new turn from the complete prefix and disables caching in training.

### Same gradient, different batch shapes

[The gradient test](../tests/test_agent_training.py#L459-L525) has five trajectories. Their true lengths are 4, 3, 2, 4 and 3. Count the padded slots for each choice below. For a slice, multiply its longest length by its row count.

| Micro-batch size | Slice lengths | Slots | Weights on the slice means |
|---:|---|---:|---|
| 1 | `[4] [3] [2] [4] [3]` | 16 | 1/5 each |
| 2 | `[4,3] [2,4] [3]` | 19 | 2/5, 2/5, 1/5 |
| 3 | `[4,3,2] [4,3]` | 20 | 3/5, 2/5 |
| 5 | `[4,3,2,4,3]` | 20 | 1 |

Sizes three and five process the same total number of slots. Yet the largest forward at size three has only 12 slots, compared with 20 at size five. Total work and peak memory can move independently. The test checks that these choices produce the same gradient on the synthetic logits.

## M6.4 · Combine independent generation calls

A tool taking one second should not prevent a different episode from submitting its next prefix. With `--rollout-concurrency` above one, the example enters `collect_agent_group_concurrent` in [agent_concurrent.py](../src/mini_rl/agent_concurrent.py). The executor uses at most the smaller of concurrency and group size. Each worker owns its environment, history and recorder.

![Requests from independent sessions share a queue. One scheduler launches a bounded static batch and resolves the matching futures. A shared scheduler can batch requests across groups.](assets/shared-batching.svg)

- `BatchingTokenBackend.sample` submits an immutable prefix, timestamp and result future. That episode blocks while other episodes can run.
- The scheduler takes one request, then collects more until the cap or deadline. It calls `sample_batch` once and resolves futures in input order. Errors reach waiting callers. [test_agent_concurrent.py](../tests/test_agent_concurrent.py) tests routing and error delivery.
- The executor context waits for accepted episodes to finish before the scheduler closes. A slow last episode still delays the group. At concurrency one the example bypasses this scheduler entirely.

M6.4 shares a scheduler within a group. The figure also previews the global queue of M6.5. Each call keeps the same batch through generation. A new request waits even when a row finishes early. This limits occupancy compared with continuous batching.

### How do you catch two agents swapping answers?

Throughput and batch size can look perfect even if a worker receives another worker’s reply. [The routing test](../tests/test_agent_concurrent.py#L77-L154) puts four callers behind a barrier. Each sends a different last token. The fake backend echoes just that token, so every caller knows what it should get back no matter which thread submitted first.

```bash
uv run pytest -q tests/test_agent_concurrent.py::test_batch_scheduler_routes_results \
  tests/test_agent_training.py::test_micro_batch_gradient_equivalence
```

These two tests check what batching must preserve on each side. During generation each caller must get its own result. During training each trajectory must keep its share of the gradient.

### Why the two padding directions?

[agent_llm.py](../src/mini_rl/agent_llm.py) left-pads generation prefixes, for example `[PAD,P,Q]` beside `[A,B,C]`. The last column now holds Q and C, the correct positions for decoder-only next-token selection. The attention mask excludes the leading pad. A custom decoder could right-pad and explicitly gather each last valid position. Replay already knows every target, so right padding and shifted masks are sufficient.

## Run with fixed limits

```bash
uv run pytest -q tests/test_agent_training.py tests/test_agent_concurrent.py
uv run python examples/m6_2_agent_grpo.py --device cpu --steps 1 \
  --group-size 4 --micro-batch-size 1 --rollout-concurrency 4 \
  --rollout-batch-size 4 --batch-wait-ms 5 --tool-delay-ms 1000
```

In the real-model command, set the generation cap to one to isolate concurrent tool waits. Then change concurrency to one to remove overlap. Compare **requests per call**, action tokens and elapsed time. In the [six historical runs](benchmarks.md#m64-concurrent-generation), concurrency alone barely changed the rate with a fast tool. Add a second of waiting per call and four sessions can hide much of that delay, even with the generation cap at one. Try summing the [per-step measurements](benchmark_data/concurrent-rollout.csv) for each mode before dividing tokens by seconds.

**Check yourself** — If three agents finish and one is still sampling, where could the next three requests come from? Other groups, provided we preserve their independent rewards and versions.

[Next · Fully asynchronous agent RL](08-fully-async-agent-rl.md)
