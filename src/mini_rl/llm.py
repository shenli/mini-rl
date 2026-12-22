from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

from mini_rl.logprobs import token_logprobs


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_policy(device: str):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
    )

    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, config)
    model = model.to(device)

    model.eval()
    model.print_trainable_parameters()

    return model, tokenizer


@dataclass
class RolloutBatch:
    """A group of responses sampled from the same prompt.

    Despite its name, this structure represents one
    GRPO group rather than a complete training batch.

    Dimensions:
        B: Number of sampled responses (group size).
        P: Number of prompt tokens.
        T: Total padded sequence length.
        R: Padded response length (T - P).

    Each row contains:

        [prompt tokens | response tokens | padding]

    Example (B=2, P=3, T=6, R=3):

        input_ids:
            [[11, 12, 13, 21,  2, 0],
             [11, 12, 13, 31, 32, 2]]

        attention_mask:
            [[1, 1, 1, 1, 1, 0],
             [1, 1, 1, 1, 1, 1]]

        response_mask:
            [[0, 0, 0, 1, 1, 0],
             [0, 0, 0, 1, 1, 1]]

        old_logprobs:
            [[-0.40, -0.20,  0.00],
             [-1.60, -0.35, -0.10]]

        Token 2 represents EOS.
        Token 0 represents PAD in this example.

    Training semantics:
        - Prompt tokens provide context but do not
          directly participate in the policy loss.

        - Response tokens are actions sampled from
          the rollout policy.

        - The first generated EOS is a valid action.

        - Padding tokens are ignored by attention
          and policy loss.

        - Old log probabilities remain fixed across
          all optimizer steps using this rollout.

        - No autograd graph or KV cache is retained.

    Note:
        Policy version and rewards are stored outside
        this structure in higher-level runtime objects.
    """

    # [B, T], int64.
    # Full token sequences, including prompt, response
    # and padding.
    input_ids: torch.Tensor

    # [B, T], bool or integer.
    # True/1 for real tokens; False/0 for padding.
    # Used as input to the model's attention mechanism.
    attention_mask: torch.Tensor

    # [B, T], bool under the layout documented above.
    # True only for valid response/action tokens.
    # Determines which tokens contribute to RL loss.
    response_mask: torch.Tensor

    # [B, R], floating point under this layout.
    # Log probability of each sampled response token
    # under the behavior policy at rollout time.
    #
    # Padding positions contain placeholder values.
    # Their log probabilities must be ignored.
    old_logprobs: torch.Tensor

    # Number of tokens in the shared prompt prefix.
    prompt_len: int

    # Decoded responses, one string per sampled sequence.
    # Used for reward evaluation and debugging.
    responses: list[str]


def build_response_mask(
    response_ids: torch.Tensor,
    eos_token_ids: list[int],
) -> torch.Tensor:
    eos_ids = torch.tensor(
        eos_token_ids,
        device=response_ids.device,
    )

    is_eos = (
        response_ids.unsqueeze(-1) == eos_ids
    ).any(dim=-1)

    eos_count = is_eos.long().cumsum(dim=-1)

    return (eos_count - is_eos.long()) == 0

@torch.no_grad()
def rollout_group(
    model,
    tokenizer,
    prompt: str,
    group_size: int = 4,
    max_new_tokens: int = 12,
) -> RolloutBatch:

    device = next(model.parameters()).device

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_ids = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)

    prompt_len = prompt_ids.size(1)

    prompt_ids = prompt_ids.repeat(
        group_size, 1
    )

    eos_ids = model.generation_config.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    pad_id = tokenizer.pad_token_id

    if pad_id is None:
        pad_id = eos_ids[0]

    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        eos_token_id=eos_ids,
        pad_token_id=pad_id,
        use_cache=True,
        num_beams=1,

        # Return generation metadata and per-step scores.
        return_dict_in_generate=True,
        output_scores=True,
    )

    outputs = model.generate(
        input_ids=prompt_ids,
        attention_mask=torch.ones_like(prompt_ids),
        generation_config=config,
    )

    input_ids = outputs.sequences.clone()

    response_ids = input_ids[:, prompt_len:]

    response_mask = build_response_mask(
        response_ids,
        eos_ids,
    )

    attention_mask = torch.cat(
        [
            torch.ones_like(prompt_ids),
            response_mask.long(),
        ],
        dim=1,
    )

    old_logprobs = []

    for t, scores in enumerate(outputs.scores):
        logprobs = torch.log_softmax(
            scores.float(), dim=-1
        )

        actions = response_ids[:, t:t + 1]

        selected = logprobs.gather(
            dim=-1,
            index=actions,
        ).squeeze(-1)

        old_logprobs.append(selected)

    old_logprobs = torch.stack(
        old_logprobs, dim=1
    )

    old_logprobs = old_logprobs.masked_fill(
        ~response_mask, 0.0
    )

    responses = tokenizer.batch_decode(
        [
            ids[mask].tolist()
            for ids, mask in zip(
                response_ids, response_mask
            )
        ],
        skip_special_tokens=True,
    )

    return RolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_mask=response_mask,
        old_logprobs=old_logprobs,
        prompt_len=prompt_len,
        responses=responses,
    )


def response_logprobs(
    model,
    batch: RolloutBatch,
) -> torch.Tensor:
    """Recompute response-token log probabilities.

    Uses teacher forcing on the sequences collected during rollout.

    Returns:
        Current policy log probabilities with shape [B, R],
        where R is the padded response length.

    Notes:
        Prompt-only prediction positions are excluded.
        The returned tensor retains the computation graph.
        Padding tokens are excluded later by the loss mask.
    """
    outputs = model(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        use_cache=False,
    )

    start = batch.prompt_len - 1

    logprobs = token_logprobs(
        outputs.logits[:, start:, :],
        batch.input_ids[:, start:],
    )

    return logprobs