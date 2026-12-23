# 06 · Who wrote each token?

[All lessons](README.md) · [Previous · Asynchronous RL](05-async-rl.md)

Here’s the point where two attempts in the [scripted demo](../examples/m6_1_agent_rollout.py) diverge. Both agents have just read `apple = 17`.

| | Attempt 0 | Attempt 1 |
|---|---|---|
| Next decision | Ask for banana | Submit 17 |
| New information | `banana = 25` | — |
| Final answer | 42 | 17 |
| Reward | 1 | 0 |

We’d like the model to ask for the banana more often. We’d also like it to use the value it gets back. But the number 25 came from the store. How do we let the model **read** that number without training it to **say** that number?

Lilian Weng’s [overview of LLM agents](https://lilianweng.github.io/posts/2023-06-23-agent/) distinguishes tool use, planning and memory. Here we can study tool use in isolation. The entire history fits in the current conversation, and the task already tells the agent which keys to fetch.

## M6.1 · Separate the problem, world and score

In [agent.py](../src/mini_rl/agent.py), `Task.instruction` describes the goal. `Environment.reset` initializes an episode and may return an observation. `tools` advertises schemas, `execute` applies a parsed tool call and `close` releases state. `Verifier.evaluate(task, env, final_answer)` runs while the environment is still open. The episode closes it in `finally`, including on failure.

[lookup_env.py](../src/mini_rl/lookup_env.py) implements the three roles. `LookupSumTask` has two distinct keys and hidden records. `KVStoreEnv` creates a fresh dictionary on reset. Its only tool reads a value. `LookupSumVerifier` recomputes the sum from task records. A lucky guess can earn one point even with zero successful lookups.

![The assistant looks up apple and banana in its own session, receives 17 and 25 as tool context and submits 42 to the verifier.](assets/agent-trajectory.svg)

Follow a successful attempt in [m6_1_agent_rollout.py](../examples/m6_1_agent_rollout.py). The initial user message includes the instruction, serialized tool specs, a cat-and-dog worked example and JSON rules. These are the subsequent messages with compact JSON spacing.

```text
assistant  {"type":"tool_call","name":"lookup","arguments":{"key":"apple"}}
tool       {"ok":true,"key":"apple","value":17}
assistant  {"type":"tool_call","name":"lookup","arguments":{"key":"banana"}}
tool       {"ok":true,"key":"banana","value":25}
assistant  {"type":"final","answer":42}
```

Each `Turn` keeps the raw output, parsed action and optional observation. The final turn has no observation. The resulting `Trajectory` has reward 1, `terminated=True` and `truncated=False`. An early integer answer of 17 terminates but earns zero. Hitting the turn cap without a final answer truncates and passes `None` to the verifier.

`parse_action` can unwrap a single JSON fence. Extra fields or a string answer like `"42"` fail the schema. Invalid JSON and invalid schemas produce a tool-role error with corrective feedback. An unknown key produces a tool error. The policy may retry within its turn budget. If every attempt fails parsing, all rewards are zero and GRPO cannot distinguish attempts.

`rollout_agent_group` repeats one task with a fresh environment per trajectory. [test_agent.py](../tests/test_agent.py) checks isolation, recovery, truncation, verification order and cleanup. Remote tools, side-effect retries, sandboxing and artifact-based grading would need additional contracts.

### Can you score without calling a tool?

Read the last sentence of [the task instruction](../src/mini_rl/lookup_env.py). It tells the agent not to guess. Now look at `LookupSumVerifier.evaluate`. It compares the submitted integer to the sum. How much reward can a program collect by **always guessing**?

Take every ordered pair of values from 1 through 9, the [agent driver’s default range](../examples/m6_2_agent_grpo.py#L90-L103). Leave out the irrelevant orange record. For each of the 81 tasks, submit four scripted guesses. One script repeats 9. The other tries 9, 10, 11 and 12 in order. Neither reads the prompt.

![Each cell is one pair of hidden values. Repeating nine scores four times on eight pairs. Four distinct guesses score once on 32 pairs. Both earn 32 rewards without a lookup.](assets/guessing-rewards.svg)

Here is the whole experiment. It goes through the real parser, episode loop, environment and verifier. It requires no model or training.

```bash
uv run python - <<'PY'
from itertools import product
from mini_rl.agent import rollout_episode
from mini_rl.lookup_env import KVStoreEnv, LookupSumTask, LookupSumVerifier

class Guess:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, messages):
        return '{"type":"final","answer":%d}' % self.answer

for guesses in [(9, 9, 9, 9), (9, 10, 11, 12)]:
    wins = solved = mixed = lookups = 0
    for a, b in product(range(1, 10), repeat=2):
        task = LookupSumTask(("apple", "banana"), (("apple", a), ("banana", b)))
        hits = 0
        for guess in guesses:
            env = KVStoreEnv(task.records)
            trace = rollout_episode(task, Guess(guess), env, LookupSumVerifier())
            hits += int(trace.reward)
            lookups += env.successful_lookups
        wins += hits
        solved += hits > 0
        mixed += 0 < hits < 4
    print(guesses, wins, solved, mixed, lookups)
PY
```

| Fixed guesses | Correct attempts | Tasks with a hit | Mixed groups | Successful lookups |
|---|---:|---:|---:|---:|
| 9, 9, 9, 9 | 32/324 | 8/81 | 0 | 0 |
| 9, 10, 11, 12 | 32/324 | 32/81 | 32 | 0 |

Check the output by hand. Eight ordered pairs sum to 9, so the first script earns `8 × 4 = 32` points. The second earns `8 + 9 + 8 + 7 = 32`. Four attempts cover four times as many tasks with **exactly the same mean reward**. These are fixed lists of guesses, so the independent-draw [pass@k formula](01-reinforce.md#what-can-eight-guesses-tell-us) does not apply.

The first script gets either four ones or four zeros on every task. Its groups would all disappear under dynamic filtering. The second produces 32 groups with a preference between answers, all without using a tool. These scripts have no trainable parameters. The experiment isolates what the verifier rewards, with no claim that Qwen learned this shortcut.

Training a policy with a program that checks its answers is one form of **reinforcement learning with verifiable rewards** (RLVR). The program defines what earns a point. If you care about tool use, inspect a winning trajectory. Even two successful lookups could be two reads of the same key. Check the keys, the observations and the order of the final answer.

## M6.2 · Keep the actual sampled IDs

`RecordingPolicy` in [agent_llm.py](../src/mini_rl/agent_llm.py) bridges messages to tokens. It encodes a Qwen system block, a user block with the initial prompt, and an open assistant block. Later it validates the previous history and encodes each tool observation as a **user** block beginning with `Tool observation:`, followed by a new assistant header.

`HuggingFaceBackend` samples with temperature 1, top-k 0, top-p 1, one beam and repetition penalty 1. `unpack_generation_batch` pairs exact IDs with FP32 log probabilities gathered from generation scores through the first sampled `<|im_end|>`. The recorder decodes for parsing but never retokenizes previous answers.

[test_agent_training.py](../tests/test_agent_training.py) uses a fake backend where 99 is the end token and each encoded context is a single synthetic ID. Here is its successful trace.

```text
input_ids       101    21    99   102    22    99   103    23    99
action_mask       0     1     1     0     1     0     0     1     1
old_logprobs      0   −.2   −.1     0   −.3     0     0   −.4   −.2
```

The second tool call ends without sampling 99. Before the next observation the recorder inserts that separator as context. The other two occurrences of 99 were sampled actions. An observation after the final allowed tool call can appear in the message trace without entering a subsequent model prefix.

![Each real input receives attention. Only sampled action targets receive loss, using logits one position earlier.](assets/shifted-token-mask.svg)

### Replay the entire history

`RecordingPolicy.finish` freezes the token lists as a `TokenTrajectory`. [agent_training.py](../src/mini_rl/agent_training.py) right-pads rows during collation. For B rows and width T, attention marks all real tokens, including tools. The action mask selects only sampled IDs. In `action_logprobs` the crucial intersection is

```python
mask = (
    batch.action_mask[:, 1:]
    & batch.attention_mask[:, 1:]
)
```

Index `logits[:, :-1, :]` with this `[B,T−1]` mask to get `[N,V]` for N actions. Gather the corresponding next IDs and compare with `batch.old_logprobs[:, 1:][mask]`. Causal attention preserves dependencies on previous observations. `agent_grpo_loss` scatters token losses back by row, divides by each action count and averages trajectories. No gradients flow into the tool.

## Run both versions

```bash
uv run python examples/m6_1_agent_rollout.py
uv run pytest -q tests/test_agent.py tests/test_agent_training.py
uv run python examples/m6_2_agent_grpo.py --device cpu --steps 1 --group-size 4 --micro-batch-size 1
```

The scripted demo produced `[1.0, 0.0, 0.0, 0.0]` locally. [m6_2_agent_grpo.py](../examples/m6_2_agent_grpo.py) uses one real model for collection and replay. Its defaults allow four turns of up to 64 new tokens each. Inspect rewards and the first trajectory before interpreting the printed ratios. Constant rewards skip the update.

Go back to the first table. Both attempts made the same first call. The successful one receives a positive advantage on **all** its sampled tokens, including that first call. The failed one receives a negative advantage even on its perfectly sensible first call. We know who wrote each token, but the final reward doesn’t tell us which particular decision deserved credit. [The shared-token calculation](02-grpo.md#does-a-shared-first-token-cancel-out) shows why these opposing contributions need not cancel when the action counts differ.

There’s a practical consequence too. The successful attempt needed another turn, so the two histories have different lengths. How much memory do we waste when we train them together?

[Next · Memory and batched generation](07-memory-and-batched-generation.md)
