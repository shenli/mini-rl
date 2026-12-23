# Benchmarks and reproduction notes

[Filtering](#m5-overlap-and-filtering) · [Memory](#m63-training-memory) · [Concurrent rollout](#m64-concurrent-generation) · [Async settings](#m65-scheduler-sensitivity) · [Scheduling policies](#m66-four-scheduling-policies) · [Counter definitions](#how-to-read-the-asynchronous-counters)

These are **historical measurements**, one run per configuration. The tables preserve the recorded run summaries, and the [60 rollout measurements](benchmark_data/concurrent-rollout.csv) come from copies of the per-step logs. The original GPU logs aren’t in Git. The charts use the values below. The GPU runs haven’t been repeated for this write-up.

**What counts as a baseline?** The [three-bit policy](../examples/m2_grpo.py) learns a sequence. The [first language model](../examples/m3_llm_grpo.py) and [worker pool](../examples/m4_3_worker_pool.py) solve arithmetic prompts. The later agents look up two values and return their sum over several turns. Comparing all of them on tokens per second would mix different tasks and timing boundaries. Each [README comparison](../README.md#three-single-gpu-experiments) instead starts from a specific setting of the same agent driver.

| Question | What to measure | What counts |
|---|---|---|
| Will the update fit? | Peak allocated MiB | Live PyTorch allocations during training, including the model |
| How fast can the agents act? | Rollout action tokens/s | All sampled action tokens over collection time |
| How much data reaches the Trainer? | Effective action tokens/s and group utilization | Consumed action tokens over runtime wall time, and consumed groups divided by admitted groups |

The last rate can include attempts that yield no gradient. A long unsuccessful trajectory contributes many tokens. None of these metrics measures time to a target reward. The comparisons use different models, workloads and clocks. Their ratios cannot be multiplied.

## Measurement context

Development used a Mac with MPS or CPU. The reported setup for the agent measurements was Ubuntu with one 16 GB RTX 4070 Ti Super-class GPU. `nvidia-smi` reported 16,376 MiB total and one PyTorch out-of-memory report gave 15.54 GiB capacity. Exact hardware, driver, model revision and library versions across runs are unconfirmed.

| Agent experiments | Checkpoint | Total parameters | Trainable LoRA parameters |
|---|---|---:|---:|
| Single-model training and batched generation | `Qwen/Qwen2.5-1.5B-Instruct` | 1,544,803,840 | 1,089,536 (0.0705%) |
| Asynchronous training and rollout scheduling | `Qwen/Qwen2.5-0.5B-Instruct` | 494,573,440 | 540,672 (0.1093%) |

The [agent loader](../examples/m6_2_agent_grpo.py#L50-L60) requests BF16 on CUDA when `torch.cuda.is_bf16_supported()` succeeds and FP32 otherwise. Actual run dtypes are unconfirmed. The async experiments used two independent copies on `cuda:0` in one process.

The single-model agent script seeds PyTorch and its task RNG with 42. In [the asynchronous driver](../examples/m6_5_async_agent_rl.py#L320-L331) the PyTorch seed line is indented after `parser.error` inside an invalid-argument branch and does not run. Only the task generator explicitly uses 42 on the valid path. Even a fixed sampler seed would leave the order in which threads draw samples free to change.

**To reproduce a configuration**, use Bash from the checkout root after [setup](../README.md#quick-start). The commands below reconstruct the experiments with the checked `m6.6` CLI and save output in fresh directories. Copy logs to persistent storage. Each command can download a model and use substantial GPU memory. The [roadmap](../README.md#milestone-roadmap) links the historical tags. To study an earlier implementation, use a separate checkout of its tag and run `uv sync` there. Settings that were missing from the summaries use driver defaults unless noted.

## M5 overlap and filtering

### One batch ahead

With two CUDA rollout workers, a CUDA Trainer, eight prompts per step, four answers per prompt and 20 steps, the lookahead run took **10.548 s** at **224.78 response tokens/s**. It recorded 26 optimizer steps and maximum lag one. There is no matching duration for the synchronous worker pool, so we can’t calculate a speedup.

The [timer](../examples/m5_1_async_rl.py#L166-L185) wraps `run_pipeline`, including initial synchronization and first collection, after service creation and before process shutdown. [Response masks](../src/mini_rl/async_pipeline.py#L42-L48) count the valid response tokens in the batches. The current [arithmetic loader](../src/mini_rl/llm.py#L14-L25) requests FP32 Qwen2.5-0.5B-Instruct. Each process loads its own model. These reconstructions place all three on one GPU and use the default two update epochs.

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "Logs in $logs"
uv run python examples/m5_1_async_rl.py \
  --train-device cuda:0 --rollout-devices cuda:0 cuda:0 \
  --prompts-per-step 8 --group-size 4 --steps 20 --update-epochs 2 \
  2>&1 | tee "$logs/lookahead.log"
```

### Fully asynchronous arithmetic

Both runs used two rollout workers, eight groups per step, four answers per group, capacity 16 and maximum lag one. Easy addition uses operands 0–9. The harder run changed the operands, filtering **and** step count.

| Case | No-filter/easy | Dynamic filter/harder (operands 10–99) |
|---|---:|---:|
| Requested steps | 20 | 10 |
| Total time (s) | 6.936 | 56.293 |
| Generated | 183 | 1599 |
| Consumed | 160 | 80 |
| Filtered | 0 | 1517 |
| Stale | 8 | 0 |
| Shutdown dropped | 15 | 2 |
| Raw rollout reward | 0.992 | 0.963 |
| Generated throughput tok/s | 256.76 | 413.49 |
| Effective training throughput tok/s | 225.04 | 21.39 |
| Optimizer steps | 6 | 20 |
| Backpressure waits | 7 | 0 |
| Peak reserved/capacity | 16/16 | 10/16 |

How can a run generate 413.49 tokens/s but supply only 21.39 tokens/s to training? Equal rewards leave no preference between answers. The filter rejected 1,517 of 1,599 groups (94.87%). All ten consumed batches still supported updates. In a separate easy run with filtering on, the prompt source ran out with five groups ready, eight required and 4,947 filtered. The [runtime](../src/mini_rl/fully_async.py#L402-L413) calls the ready count `buffered`. Treat these as different task mixes, with no speedup claim.

In [the driver](../examples/m5_2_fully_async_rl.py), timing starts **after** `runtime.start(snapshot)` synchronizes workers and starts producers. It ends after `runtime.close()`, before process teardown. Generated throughput counts valid response tokens across generated groups, including discarded work. Effective throughput counts only tokens in groups taken for training. Raw reward averages over generated trajectories. Reserved slots count buffered and in-flight groups. Backpressure waits count producer waits for capacity while unpaused.

The `m5.2` tag used operands 0–9. Commit `7f01ccf` added both addend flags. Use that revision or later for the following matrix.

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "Logs in $logs"
for mode in easy harder; do
  case "$mode" in
    easy)   settings=(--steps 20 --min-addend 0 --max-addend 9 --no-dynamic-filter) ;;
    harder) settings=(--steps 10 --min-addend 10 --max-addend 99 --dynamic-filter) ;;
  esac
  uv run python examples/m5_2_fully_async_rl.py \
    --train-device cuda:0 --rollout-devices cuda:0 cuda:0 \
    --groups-per-step 8 --group-size 4 --buffer-capacity 16 \
    --max-policy-lag 1 --update-epochs 2 --max-prompts 5000 \
    "${settings[@]}" 2>&1 | tee "$logs/$mode.log"
done
```

## M6.3 training memory

Full-group training on the 1.5B model ran out of CUDA memory at [`action_logits = shifted_logits[mask].float()`](../src/mini_rl/agent_training.py#L175) with 670 action tokens. The attempted allocation was 390 MiB. PyTorch already had 14.42 GiB allocated and about 142.44 MiB remained free. **The failure gives no successful peak for size four.** An earlier MPS run also ran out of memory. Keep allocator safety limits enabled.

The two successful runs below used the same first rollout of four trajectories, six turns maximum, up to 96 new tokens per turn and two training epochs. Compare **only the first step** of the ten-step size-one run with the single size-two step.

| Metric (first training step) | Micro-batch size 1 | Micro-batch size 2 |
|---|---:|---:|
| Group size | 4 | 4 |
| Micro-batches per epoch | 4 | 2 |
| Valid tokens | 3159 | 3159 |
| Action tokens | 670 | 670 |
| Padded token slots | 3159 | 4006 |
| Padding rate | 0.00% | 21.14% |
| Train time (s) | 0.881 | 1.148 |
| Train throughput (valid tok/s across epochs) | 7168.52 | 5502.87 |
| Action throughput (tok/s across epochs) | 1520.39 | 1167.12 |
| Peak allocated (MiB) | 6262.5 | 9980.3 |
| Peak reserved (MiB) | 7348.0 | 11322.0 |
| Rollout time (s) | 7.803 | 7.848 |

A padded slot is any position in a padded rectangle. The size-two slices spent `(4006 − 3159) / 4006 = 21.14%` of their slots on padding. Single rows eliminated those 847 extra positions. They also allowed backward to free saved activations before replaying the next trajectory, reducing the size of temporary logits. The [gradient weighting](07-memory-and-batched-generation.md) preserves the group objective. First-epoch losses and probability ratios still differed numerically.

Going from two rows to one reduced peak allocated memory by **37.25%**, shortened training by **23.26%** and raised valid-token throughput by **30.27%** in this comparison. More uniform sequence lengths may favor a larger micro-batch.

The [training loop](../examples/m6_2_agent_grpo.py#L482-L618) synchronizes CUDA and resets peak counters after rollout and reward preparation. It times collation, device transfer, forward and backward passes, clipping, updates, epoch reporting, final gradient clearing and synchronization. Valid throughput counts `3,159 × 2` tokens and action throughput counts `670 × 2` over the same interval. Logged times are rounded. Peak allocated measures live tensor allocations. Peak reserved includes allocator caches and overlaps allocated memory. A process total from `nvidia-smi` can also include CUDA contexts and other allocations.

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "Logs in $logs"
for mb in 1 2; do
  case "$mb" in 1) steps=10 ;; 2) steps=1 ;; esac
  uv run python examples/m6_2_agent_grpo.py \
    --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \
    --group-size 4 --micro-batch-size "$mb" --update-epochs 2 \
    --max-turns 6 --max-new-tokens 96 --steps "$steps" \
    2>&1 | tee "$logs/mb-$mb.log"
done
```

These flags also exist at `m6.3`. Check action counts, lengths and rewards when comparing new runs. Equal rewards skip the training measurement.

**Training trace.** The ten size-one groups had `1, 3, 4, 3, 4, 4, 4, 4, 3, 4` correct answers out of four (34/40 total), eight optimizer steps and six skips. An earlier 0.5B agent run at `m6.2` reported 25/40 and 12 optimizer steps. The tasks differed, and even a lucky final guess can satisfy the verifier. These are training outcomes. They cannot establish a quality gain from micro-batching.

## M6.4 concurrent generation

The 1.5B model ran ten groups of four trajectories per configuration with training micro-batch one, at most six turns and 96 new tokens per turn. The [rollout timer](../examples/m6_2_agent_grpo.py#L293-L346) starts after task creation and ends before reward preparation and training. It includes collection, tool calls and any per-group worker setup and teardown. The scheduler batches requests within one group. Concurrency one bypasses it.

### All ten groups per run

The [per-step CSV](benchmark_data/concurrent-rollout.csv) contains the 60 logged times and sampled action counts. Sum both columns **within each run** before dividing. For example, C gives `2833 / 17.561 = 161.32` action tokens/s. Averaging ten per-step rates would give short groups too much weight.

**No added delay**

| Mode | Concurrency | Generation batch cap | Sum rollout s | Action tokens | Aggregate rollout tok/s | Generation requests | Generation batches | Correct trajectories |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Sequential | 1 | 1 | 32.208 | 2646 | 82.15 | 131 (from turn totals) | Not separately logged | 32/40 |
| B Concurrent only | 4 | 1 | 40.367 | 3363 | 83.31 | 138 | 138 | 32/40 |
| C Concurrent + batching | 4 | 4 | 17.561 | 2833 | 161.32 | 134 | 39 | 34/40 |

Four sessions alone changed 82.15 to 83.31 tokens/s. They still needed 138 separate calls in B. Allowing four requests per call in C packed 134 requests into 39 calls, or 3.44 on average. The observed C/A rate ratio was **1.96×**. Different token counts and rewards make this an aggregate comparison across sampled trajectories.

**One second of simulated delay per tool call**

| Mode | Concurrency | Batch cap | Sum rollout s | Action tokens | Aggregate rollout tok/s | Generation requests | Generation batches | Correct trajectories |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 Sequential | 1 | 1 | 100.861 | 2390 | 23.70 | 129 (from turn totals) | Not separately logged | 36/40 |
| D2 Concurrent only | 4 | 1 | 43.227 | 3024 | 69.96 | 138 | 138 | 30/40 |
| D3 Concurrent + batching | 4 | 4 | 29.337 | 2136 | 72.81 | 125 | 40 | 35/40 |

Here four concurrent sessions could make progress while others waited, even at batch cap one. D2 reached 69.96 tokens/s before batching, and D3 reached 72.81, **3.07×** D1's rate. A sleeping lookup tool tells us little about real network or sandbox latency. Sequential request counts in both tables come from turn totals. Separate batch counters were unavailable for those runs.

### A closer look at three-turn groups

Restrict each run after collection to groups where all four attempts succeeded and **each took exactly three turns**. The subsets have different sizes and sampled trajectories. The summaries do not identify the selected prompts. These means describe a subset, with no pairing across runs.

| Mode | No delay · groups | Mean seconds | Mode | 1 s delay · groups | Mean seconds |
|---|---:|---:|---|---:|---:|
| A | 6 | 2.197 | D1 | 7 | 10.185 |
| B | 6 | 2.197 | D2 | 5 | 3.241 |
| C | 7 | 0.732 | D3 | 6 | 2.743 |

The no-delay ratio of mean times A/C is about 3.00. D3 took 73.1% less time per selected group than D1 (six groups versus seven, D1/D3 ≈ 3.71). The CSV has no per-trajectory turns or success labels, so the reported subsets cannot be reconstructed from it.

### Reproduce both delay settings

The `m6.4` tag and current driver default to a 5 ms collection window, one concurrent episode, batch cap four and zero delay. The historical no-delay C command explicitly set the window to 5 ms. This reconstruction makes it explicit for every run. The window has no effect on the sequential path. For each delay, the loop runs sequential, concurrent only and concurrent with batching in that order.

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "Logs in $logs"
for delay in 0 1000; do
  for config in "1 1" "4 1" "4 4"; do
    read -r concurrency cap <<< "$config"
    uv run python examples/m6_2_agent_grpo.py \
      --model Qwen/Qwen2.5-1.5B-Instruct --device cuda:0 \
      --steps 10 --group-size 4 --micro-batch-size 1 \
      --max-turns 6 --max-new-tokens 96 --batch-wait-ms 5 \
      --rollout-concurrency "$concurrency" --rollout-batch-size "$cap" \
      --tool-delay-ms "$delay" 2>&1 | tee "$logs/$delay-$concurrency-$cap.log"
  done
done
```

## M6.5 scheduler sensitivity

The [asynchronous driver](../examples/m6_5_async_agent_rl.py) now batches across groups. Run letters restart here. All seven runs used two 0.5B models on the same GPU, ten iterations, four trajectories per group, two groups per step and one trajectory per training micro-batch. Both later scheduling switches stay off. The default task maximum is nine. Only E used 99 and dynamic filtering.

| Run | Active groups | Gen batch cap | Buffer cap | Max lag | Mock tool ms | Dynamic filter | Task max value |
|---|---:|---:|---:|---:|---:|---|---|
| A | 4 | 4 | 8 | 1 | 0 | Off | Default |
| B | 4 | 4 | 8 | 1 | 1000 | Off | Default |
| C | 8 | 4 | 16 | 1 | 1000 | Off | Default |
| D | 8 | 4 | 16 | 0 | 1000 | Off | Default |
| E | 4 | 4 | 8 | 1 | 0 | On | 99 |
| F | 8 | 8 | 16 | 1 | 1000 | Off | Default |
| G | 8 | 4 | 16 | 3 | 1000 | Off | Default |

Effective throughput now counts sampled actions in **consumed** groups over the entire timed runtime, including final drain. Shutdown counts unused complete groups. Syncs count installed snapshots, requests count turns sent to inference, batches count calls and queue time is the mean per executed request. See [counter definitions](#how-to-read-the-asynchronous-counters).

**Training and group outcomes**

| Run | Wall s | Effective tok/s | Generated | Consumed | Filtered | Stale | Shutdown | Optimizer steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 56.797 | 122.98 | 30 | 20 | 0 | 8 | 2 | 16 |
| B | 46.108 | 124.92 | 31 | 20 | 0 | 8 | 3 | 16 |
| C | 68.988 | 77.32 | 50 | 20 | 0 | 20 | 10 | 14 |
| D | 121.741 | 35.07 | 77 | 20 | 0 | 49 | 8 | 12 |
| E | 73.274 | 81.47 | 55 | 20 | 24 | 7 | 4 | 20 |
| F | 59.752 | 89.44 | 47 | 20 | 0 | 24 | 3 | 14 |
| G | 60.694 | 142.39 | 32 | 20 | 0 | 4 | 8 | 16 |

**Rollout model and scheduler**

| Run | Syncs | Requests | Batches | Avg batch | Queue ms |
|---|---:|---:|---:|---:|---:|
| A | 4 | 479 | 125 | 3.83 | 916.95 |
| B | 3 | 437 | 125 | 3.50 | 432.16 |
| C | 3 | 742 | 195 | 3.81 | 1165.14 |
| D | 6 | 1131 | 305 | 3.71 | 1279.36 |
| E | 7 | 844 | 216 | 3.91 | 684.72 |
| F | 3 | 709 | 113 | 6.27 | 637.37 |
| G | 2 | 539 | 139 | 3.88 | 1580.24 |

![With lag limits zero, one and three, 77, 50 and 32 groups were generated for 20 consumed. Stale counts fell from 49 to 20 to four.](assets/benchmark-policy-lag.svg)

- **B versus C.** With the same inference cap and delay, doubling active slots and buffer capacity allowed up to 32 trajectories instead of 16. Queue wait rose from 432.16 to 1,165.14 ms, stale drops from eight to 20, and throughput fell from 124.92 to 77.32. The shorter B run relative to A cannot establish a benefit from adding delay.
- **D, C and G.** Relaxing the lag limit kept more work eligible at the risk of greater policy drift. G consumed 8,642 action tokens versus 5,334 in C, including long low-reward attempts. G skipped two batches. Its higher rate says little about learning.
- **C versus F.** Doubling the inference cap raised mean batch size from 3.81 to 6.27 and reduced queue wait. Stale drops still rose from 20 to 24. A faster queue can feed the wrong work.
- **E** changed both task difficulty and filtering. Its 24 filtered groups cannot isolate the effect of either change.

The original `m6.5` implementation had no cancellation. Its counts support consumed/generated utilization. It did not print the later consumed/admitted metric. The reconstruction keeps the original default source and timeout limits, explicitly supplied for E.

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "Logs in $logs"
for run in A B C D E F G; do
  active=4; cap=4; buffer=8; lag=1; delay=0; value=9; filter=--no-dynamic-filter
  case "$run" in B|C|D|F|G) delay=1000 ;; esac
  case "$run" in C|D|F|G) active=8; buffer=16 ;; esac
  case "$run" in
    D) lag=0 ;;
    E) value=99; filter=--dynamic-filter ;;
    F) cap=8 ;;
    G) lag=3 ;;
  esac
  uv run python examples/m6_5_async_agent_rl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct --train-device cuda:0 --rollout-device cuda:0 \
    --steps 10 --group-size 4 --groups-per-step 2 --micro-batch-size 1 \
    --max-active-groups "$active" --rollout-batch-size "$cap" \
    --buffer-capacity "$buffer" --max-policy-lag "$lag" \
    --max-source-groups 500 --batch-timeout-s 120 --batch-wait-ms 5 \
    --tool-delay-ms "$delay" --max-value "$value" "$filter" \
    2>&1 | tee "$logs/$run.log"
done
```

## M6.6 four scheduling policies

These are four separate runs, even where settings match an earlier experiment. Two 0.5B models shared one GPU. Each run used four attempts per task, two groups per step, eight active slots (up to 32 trajectories), generation cap four, buffer 16, lag limit one, micro-batch one, a 1,000 ms mock delay per tool call, filtering off and ten steps. All four consumed 20 groups. **Baseline** runs the same asynchronous driver with both optional switches off. The lag limit still applies. **Admission** changes only `--staleness-aware` relative to Baseline. The table keeps the historical mode names.

![Admission raised consumed action tokens per second from 73.14 to 129.77. Each run consumed 20 groups out of 49, 22, 45 and 22 admitted respectively.](assets/benchmark-m66.svg)

| Metric | Baseline | Admission | Cancel | Both |
|---|---:|---:|---:|---:|
| --staleness-aware | Off | On | Off | On |
| --cancel-stale | Off | Off | On | On |
| Total time (s) | 91.339 | 58.102 | 59.619 | 46.746 |
| Effective tok/s | 73.14 | 129.77 | 103.76 | 129.55 |
| Optimizer steps | 14 | 18 | 16 | 16 |
| Skipped updates | 3 | 1 | 2 | 2 |
| Admitted groups | 49 | 22 | 45 | 22 |
| Generated groups | 49 | 22 | 23 | 22 |
| Consumed groups | 20 | 20 | 20 | 20 |
| Filtered groups | 0 | 0 | 0 | 0 |
| Stale groups | 18 | 0 | 3 | 0 |
| Cancelled groups | 0 | 0 | 22 | 0 |
| Shutdown dropped | 11 | 2 | 0 | 2 |
| Rollout data utilization | 40.82% | 90.91% | 44.44% | 90.91% |
| Weight syncs | 3 | 8 | 3 | 7 |
| Weight sync time (s) | 0.050 | 0.174 | 0.020 | 0.133 |
| Max consumed policy lag | 1 | 1 | 1 | 1 |
| Backpressure waits | 0 | 0 | 0 | 0 |
| Peak reserved slots / 16 | 11 | 4 | 11 | 4 |
| Generation requests | 771 | 346 | 600 | 330 |
| Generation batches | 207 | 124 | 151 | 102 |
| Average inference batch size | 3.72 | 2.79 | 3.97 | 3.24 |
| Inference time (s) | 84.001 | 41.852 | 59.431 | 31.517 |
| Average queue wait (ms) | 1659.27 | 346.73 | 1639.49 | 255.36 |
| Cancelled generation requests | 0 | 0 | 38 | 0 |

**Admission** raised the observed rate by 77.4% (1.77×) while admitting 55.1% fewer groups. Utilization rose by 50.09 percentage points, from 20/49 to 20/22. Mean queue wait fell by 79.1% and stale drops fell from 18 to zero. The peak of four reserved slots fits the [budget](09-staleness-aware-scheduling.md) of two groups per step times two eligible versions. Baseline peaked at 11 of 16 slots, so waiting for a full buffer would miss the waste. Mean inference batch size actually fell from 3.72 to 2.79.

**Cancellation** raised the observed rate by 41.9%. Twenty-two groups stopped before completion, three complete groups expired and the scheduler skipped 38 queued requests before launch. Later turns never submitted are absent from that counter. Running inference and blocking tools must still finish. The 600 executed requests and 59.619 s elapsed suggest less work here, but a change in how groups are classified cannot quantify saved GPU compute.

**Both** finished in 46.746 s versus 91.339 s at baseline, about 48.8% shorter. It executed 330 requests versus 771 (57.2% fewer). The 1.95× ratio of wall times compares equal group counts with different token totals. The token rate was 129.55, close to Admission's 129.77. Admission kept groups fresh enough that **zero cancellations** occurred with both switches on. Different sampled lengths and update counts preclude attributing the additional time difference to cancellation.

After normal drain, no groups remain active or ready. The [driver](../examples/m6_5_async_agent_rl.py#L696-L717) checks both identities.

```text
admitted  = generated + cancelled
generated = consumed + filtered + stale + shutdown_dropped
```

Every column balances. In Cancel, `45 = 23 + 22` and `23 = 20 + 0 + 3 + 0`. Using 20/23 would hide cancelled groups. The plot stacks only mutually exclusive outcomes. This [accounting](architecture.md#accounting) cannot rule out the [cancellation race](09-staleness-aware-scheduling.md#the-post-enqueue-window).

### Reproduce the four configurations

This uses a fresh temporary directory for each comparison. Inspect each log for early stopping and confirm 20 consumed groups before comparing. Unspecified settings use the [current defaults](architecture.md#units-of-work).

```bash
set -eo pipefail
logs=$(mktemp -d)
echo "$logs"
for mode in baseline admission cancel both; do
  flags=()
  case "$mode" in
    admission) flags=(--staleness-aware) ;;
    cancel) flags=(--cancel-stale) ;;
    both) flags=(--staleness-aware --cancel-stale) ;;
  esac
  uv run python examples/m6_5_async_agent_rl.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --train-device cuda:0 --rollout-device cuda:0 \
    --group-size 4 --groups-per-step 2 --steps 10 \
    --max-active-groups 8 --rollout-batch-size 4 \
    --buffer-capacity 16 --max-policy-lag 1 \
    --micro-batch-size 1 --tool-delay-ms 1000 \
    --max-turns 6 --max-new-tokens 96 --batch-wait-ms 5 \
    --no-dynamic-filter "${flags[@]}" 2>&1 | tee "$logs/$mode.log"
done
```

## How to read the asynchronous counters

The [driver](../examples/m6_5_async_agent_rl.py) starts its wall clock immediately before runtime construction, **after** loading both models, optimizer creation and initial v0 copy. It stops after context exit, including coordinator startup, first generation, training, printing inside the loop, publication and final drain. There is no separate explicit warm-up. Overlapping durations should not be summed.

| Counter | Definition |
|---|---|
| Effective throughput | Sum of `action_tokens` in taken groups divided by total wall seconds. Counts each selected token once, including uniform groups and skipped batches. Excludes context and padding. It measures neither pure inference nor exclusively gradient-producing work. |
| Optimizer steps, skipped updates | Number of epoch losses returned by `train_groups` across iterations, and iterations returning none. Two epochs per informative batch means 14 steps for seven logical updates in baseline. |
| Admitted, generated, consumed | Groups submitted to the executor, complete results reaped, and groups taken by the Trainer. A consumed group can contribute no gradient. |
| Stale, filtered, cancelled, shutdown dropped | Complete groups exceeding the lag limit, otherwise eligible uniform groups removed by optional filtering, groups discarded after cooperative cancellation, and unused complete results at close. |
| Utilization, maximum lag | Consumed/admitted (zero if none admitted). This counts groups regardless of length or compute cost. Maximum lag is the largest difference between Trainer version and group sampling version at consumption. |
| Reserved peak, backpressure waits | Peak ready plus active groups. Waits count coordinator waits at full capacity while open, with no pending snapshot and source not exhausted. They exclude waits caused solely by admission credits or the active cap. |
| Weight syncs, time | Completed coordinator installations after v0 and summed host seconds in the apply callback. Publication cost and waiting for old groups to drain are separate. Snapshots can coalesce. |
| Requests, batches, average size | Individual turn requests surviving pre-launch cancellation, nonempty `sample_batch` dispatches and their quotient. Removed queued requests increment `cancelled_requests` separately. |
| Average queue wait | Mean dispatch-start minus request submission time over executed requests, converted from seconds to ms. Includes waiting behind previous calls and the collection window. The window is no upper bound. |
| Inference time | Sum of scheduler wall intervals from batch execution start through result or exception delivery, including bookkeeping. This can overlap training and differs from device kernel time. |

See [agent_async.py](../src/mini_rl/agent_async.py) for group counters and [agent_concurrent.py](../src/mini_rl/agent_concurrent.py) for request accounting. Final scheduler stats are available after teardown.

## For a stronger comparison

To measure learning alongside speed, [evaluate frozen checkpoints on held-out tasks](further-reading.md#how-would-we-test-the-lookup-agent). A higher token rate can include longer unsuccessful attempts.

Keep each new series separate from the historical tables and CSV. Save the expanded command with stdout and stderr. Record commit, lockfile, checkpoint revision, device, driver, actual dtype, runtime versions, flags, task set, seeds and warm-up policy. Keep all but one factor fixed. Repeat each configuration, rotate run order and report median and spread alongside raw logs, lengths, action counts, rewards, skips and outcomes. Compare identical traces separately if measuring scheduler cost alone. For training, predefine a held-out success threshold and measure elapsed time to that quality. The runs here cannot answer that question.
