# 04 · Who owns the model during training?

[All lessons](README.md) · [Previous · Real LLMs and LoRA](03-real-llm-and-lora.md)

A single model must finish generating before its parameters can change. A second copy gives sampling its own lifetime. Now the hard question is whether its answers came from the policy we meant to train.

## M4.1 · Synchronize two replicas

[m4_sync_rl.py](../examples/m4_sync_rl.py) loads two independent models in one process. In [workers.py](../src/mini_rl/workers.py) the `Trainer` owns AdamW and begins at version 0. The `RolloutWorker` disables parameter gradients and starts at −1. It refuses to collect until the initial sync. Each `VersionedRollout` carries its sampling version and a detached CPU copy of the batch.

![Each model keeps a base projection. The Trainer sends a versioned CPU snapshot of the low-rank adapter to Rollout.](assets/lora-and-sync.svg)

Follow `Trainer.snapshot` into [weights.py](../src/mini_rl/weights.py). `export_weights` calls `get_peft_model_state_dict` with embedding saving disabled and copies each detached tensor to CPU. Without an independent copy, the next optimizer step could change a snapshot still in transit. `install_weights` checks keys, shapes and dtypes before `set_peft_model_state_dict`. The worker rejects equal or older versions. Only the complete adapter travels. The base, gradients and Adam moments stay local.

### Does a snapshot really freeze anything?

Suppose we put 0.25 in every trainable parameter, export v1, then add 1 to those parameters. What should a worker receive if it installs v1 **after** the addition?

[The snapshot test](../tests/test_workers.py#L41-L92) does exactly that. The live adapter now contains 1.25. The snapshot and the worker’s installed adapter both contain 0.25. The worker’s frozen base is unchanged. A version number can tell you which bytes you meant to send. Only an independent copy preserves those bytes while training continues.

| Synchronous phase | Rollout | Trainer |
|---|---|---|
| Initial sync | Install v0 | Export v0 |
| Collect | Sample four answers at v0 | Wait |
| Mixed rewards | Wait | Replay twice, step twice |
| Publish | Install v1 | Advance once to v1 |
| Next group, all equal | Sample at v1 | Skip, remain at v1 |

These are illustrative version transitions. For a fresh group the Trainer checks finite scores and agreement within 0.03 absolute tolerance before updating. [test_workers.py](../tests/test_workers.py) tests rejection of incorrect versions and inconsistent fresh scores.

### Can a fresh rollout still be wrong?

[One test](../tests/test_workers.py#L387-L403) keeps both versions at zero and adds 1 to the stored log probabilities. The version check passes. The implied ratio at replay is now `exp(−1) ≈ 0.368`. The fresh-score assertion fails and the Trainer stays at v0.

```bash
uv run pytest -q tests/test_workers.py::test_weight_snapshot_and_sync \
  tests/test_workers.py::test_fresh_rollout_logprob_mismatch
```

The first test catches a snapshot that changes while in transit. The second catches bad data even if weights arrived intact. Keep both checks when debugging the boundary between sampling and replay.

## M4.2 · Give each replica a process

[m4_2_multiprocess.py](../examples/m4_2_multiprocess.py) uses [ipc.py](../src/mini_rl/ipc.py). `ProcessClient` starts a child with `spawn` and exchanges requests and responses over a pipe. The factories in [services.py](../src/mini_rl/services.py) load their own models on the chosen devices. The parent asks for a snapshot, installs it remotely, collects a batch, scores the answers and calls the Trainer service. A client supports one caller at a time. [test_ipc.py](../tests/test_ipc.py) exercises transfer, timeouts, failed startup and remote errors.

Separate processes can target the same GPU. Budget for a model per process plus device contexts, allocator pools and temporary tensors. A shared device string does not imply shared weights or simultaneous kernels. The M6 agent runtime later returns to one process with two models.

## M4.3 · Dispatch several groups

Pass device names separated by spaces to `--rollout-devices` in [m4_3_worker_pool.py](../examples/m4_3_worker_pool.py). Each entry creates a worker. [pool.py](../src/mini_rl/pool.py) uses threads to drive the separate clients. If worker 1 finishes prompt B while worker 0 still handles A, worker 1 can take C. `collect_many` stores results by original index so rewards still match A, B, C. A failed partial sync marks the pool unhealthy. See [test_pool.py](../tests/test_pool.py).

`Trainer.update_groups` validates every version before changing parameters, computes advantages independently and omits uninformative groups from backward. Keep an eye on these two lines from [workers.py](../src/mini_rl/workers.py) at different points in the function.

```python
num_groups = len(rollouts)
# Inside the epoch, for each informative group
scaled_loss = loss / num_groups
```

If A is informative and B is constant, A still contributes half its loss. Each group backward adds to trainable `Parameter.grad` fields. At the start of each epoch `zero_grad(set_to_none=True)` clears them. After all contributing groups, `optimizer.step()` runs once. Two informative groups and two epochs therefore give four group backward passes, two optimizer steps and one new version. An entirely constant batch returns an empty loss list.

### Can a reward of 100 outweigh a reward of 1?

In [this two-group test](../tests/test_workers.py#L245-L276) both groups use the same tiny policy. Before running it, predict which action the optimizer will prefer.

| Group | Rewards for actions 0, 1 | Advantages, approximately |
|---|---|---|
| A | `[1, 0]` | `[+1, −1]` |
| B | `[0, 100]` | `[−1, +1]` |

The gradients cancel. Changing B’s rewards from `[0, 1]` to `[0, 100]` scales its mean and standard deviation together, leaving the normalized advantages essentially unchanged. If you flattened the four rewards and normalized once, action 1 would win easily. The group boundary changes what the model learns.

## Run each boundary

```bash
uv run pytest -q tests/test_workers.py tests/test_ipc.py tests/test_pool.py
uv run python examples/m4_sync_rl.py --train-device cpu --rollout-device cpu --steps 1
uv run python examples/m4_2_multiprocess.py --train-device cpu --rollout-device cpu --steps 1
uv run python examples/m4_3_worker_pool.py --train-device cpu --rollout-devices cpu --prompts-per-step 2 --steps 1
```

The last three commands load real models. The pool command uses one rollout replica to limit memory. With enough memory, use `--rollout-devices cpu cpu` to see two worker PIDs and independent dispatch.

**Check yourself** — Which idle interval remains even with enough workers for every prompt? The synchronous Trainer waits for the slowest group, and every worker waits through training. The next lesson moves collection into that interval.

[Next · Asynchronous RL](05-async-rl.md)
