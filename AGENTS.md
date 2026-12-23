# Working on mini-rl

Keep the progression from scalar derivatives to asynchronous agent RL readable.
Preserve the earlier examples as teaching steps and the final M6.6 contracts.
Use [the code map](docs/README.md) to locate the relevant test and driver first.

## Verified checkout

- [.python-version](.python-version) selects 3.12. [pyproject.toml](pyproject.toml)
  allows Python >=3.12. The examples were checked with Python 3.12.13
  and uv 0.11.6. The repository doesn’t pin uv.
- Run from the repository root. `uv sync` installs the locked environment
  including the pytest and Ruff development group.
- `uv run pytest -q` runs the full CPU-friendly suite, including subprocess tests.
  `uv run pytest -q tests/test_agent_async.py` isolates the final coordinator.
- `uv run ruff check` uses E, F and I rules, Python 3.12 and an 88-column limit.
  Compare against the starting tree. Avoid unrelated automatic fixes.
- `uv run python examples/m6_1_agent_rollout.py` exercises scripted tools.
  `uv run python examples/m6_5_async_agent_rl.py --help` checks the final CLI.
- The suite has no configured real-model marker. Treat model downloads,
  device training and benchmarks as separate opt-in runs. Record the hardware
  and flags. Never infer GPU coverage from mock results.

## Contributor guidance

Prefer small typed functions, dataclasses for records and Protocols for boundaries.
Write English docstrings for significant APIs. Comment on why a mask is shifted,
who owns state or what a lock protects. Avoid line-by-line narration, new
frameworks and dependencies unrelated to the change.

### Preserve learning semantics

- Keep actual sampled IDs, behavior log probabilities and prefixes aligned.
  Never reconstruct sampled actions by decoding and encoding text again.
- Keep sampling, environment calls and rewards outside autograd. Use detached
  old scores and advantages. Replay known actions with gradients enabled.
- Shift predictions and targets once. Prompt, tool, synthetic boundary and
  padding tokens have no direct action loss. Keep real context visible.
- Normalize a full task group before slicing. Average valid actions within
  each trajectory. Weight a micro-batch by its fraction of the group.
- Preserve each driver's group denominator. M4 divides by all supplied groups.
  M6.5 divides by informative groups. Test an uneven split and equal rewards.
- Clear trainable gradients before accumulation and step once per update epoch.
  Publish one version after a successful logical update. Skip without advancing
  if the driver finds no signal.

### Preserve runtime boundaries

- Give one scheduler ownership of shared generation. Keep versions increasing.
  Publish independent CPU adapter copies. Drain before installation. Treat
  mutation during inference as a correctness bug. See the [known race](docs/09-staleness-aware-scheduling.md#the-post-enqueue-window).
- Reserve complete groups under the same condition lock used to check predicates,
  change state and notify. Recheck predicates after every wakeup.
- Count ready and active groups against capacity. With admission enabled, keep
  taken groups charged to the Trainer lease until `publish_weights` or
  `finish_batch_without_update`. Reject a second take under a live lease.
- Share one cancellation token per group. Keep the slot through settlement of
  all episode futures. Check outstanding backend work separately when reasoning
  about drain safety. Discard incomplete groups and surface unexpected failures.
- Close environments unconditionally. Join workers and the scheduler on exit.
  Check both [conservation identities](docs/architecture.md#accounting) after normal drain.

### Test and hand off

- Prefer deterministic fake backends, scripted observations and Events over
  sleeps for races. Always release blocked fakes in a finally block.
- Exercise stale results, cancellation before and during generation, lease
  release on a skip, filtering, exhausted sources, timeouts and failure cleanup.
- For loss changes, check padding, sampled EOS, gradient masks, old-score
  alignment and micro-batch gradient equivalence. Run the full suite afterward.
- Update the affected lesson, example commands, figure and metric definitions
  together. Verify links and CLI help. Label historical measurements and
  illustrative traces. Never invent results, tags or benchmark settings.
- Inspect `git status --short` and the diff. Preserve user edits and annotated
  milestone tags. Keep commits focused when requested. Never tag or push
  without explicit authorization.
