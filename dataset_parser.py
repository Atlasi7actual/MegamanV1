"""Parse tagged instruction/response corpora and prepare causal-LM examples."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_PAIR_PATTERN = re.compile(
    r"<USER_PROMPT>(.*?)</USER_PROMPT>\s*"
    r"<IDEAL_RESPONSE>(.*?)</IDEAL_RESPONSE>",
    flags=re.DOTALL,
)


@dataclass(frozen=True)
class DatasetPair:
    """One validated user prompt and its expected assistant response."""

    prompt: str
    response: str


@dataclass(frozen=True)
class PreparedExample:
    """Tokenized conversation with prompt tokens masked from the training loss."""

    input_ids: list[int]
    labels: list[int]
    prompt: str
    response: str
    item_id: int = 0


class DatasetFormatError(ValueError):
    """Raised when a corpus contains malformed or empty tagged examples."""


def parse_tagged_text(text: str) -> list[DatasetPair]:
    """Parse all complete prompt/response pairs from tagged corpus text."""
    if not text.strip():
        raise DatasetFormatError("The selected corpus is empty.")

    pairs = [
        DatasetPair(prompt.strip(), response.strip())
        for prompt, response in _PAIR_PATTERN.findall(text)
    ]
    open_prompts = text.count("<USER_PROMPT>")
    close_prompts = text.count("</USER_PROMPT>")
    open_responses = text.count("<IDEAL_RESPONSE>")
    close_responses = text.count("</IDEAL_RESPONSE>")
    if not pairs or (
        open_prompts != len(pairs)
        or close_prompts != len(pairs)
        or open_responses != len(pairs)
        or close_responses != len(pairs)
    ):
        raise DatasetFormatError(
            "Malformed corpus: each example must contain exactly one "
            "<USER_PROMPT>...</USER_PROMPT> followed by "
            "<IDEAL_RESPONSE>...</IDEAL_RESPONSE>."
        )

    for index, pair in enumerate(pairs, start=1):
        if not pair.prompt or not pair.response:
            raise DatasetFormatError(
                f"Example {index} has an empty prompt or ideal response."
            )
    return pairs


def read_tagged_file(path: str | Path) -> list[DatasetPair]:
    """Read and parse a UTF-8 tagged corpus file."""
    corpus_path = Path(path)
    try:
        text = corpus_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise DatasetFormatError(
            f"Could not read dataset file '{corpus_path}': {exc}"
        ) from exc
    except UnicodeError as exc:
        raise DatasetFormatError(
            f"Dataset file '{corpus_path}' is not valid UTF-8: {exc}"
        ) from exc
    return parse_tagged_text(text)


def _encode(tokenizer: Any, text: str) -> list[int]:
    """Encode text into a plain list of token ids without tensor wrappers."""
    encoded = tokenizer(text, add_special_tokens=True)
    input_ids = encoded["input_ids"]
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return [int(token_id) for token_id in input_ids]


def format_conversation(tokenizer: Any, prompt: str, response: str) -> str:
    """Format one example with the tokenizer's native chat template if available."""
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        return str(tokenizer.apply_chat_template(messages, tokenize=False))
    return f"User: {prompt}\nAssistant: {response}"


def _tokenize_conversation(
    tokenizer: Any, prompt: str, response: str
) -> tuple[list[int], int]:
    """Return full conversation ids and the token boundary before the answer."""
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    if getattr(tokenizer, "chat_template", None):
        full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        return [int(value) for value in full_ids], len(prompt_ids)

    full_ids = _encode(tokenizer, f"User: {prompt}\nAssistant: {response}")
    prompt_ids = _encode(tokenizer, f"User: {prompt}\nAssistant:")
    return full_ids, len(prompt_ids)


def prepare_examples(
    pairs: list[DatasetPair],
    tokenizer: Any,
    max_seq_len: int,
    mask_user_prompt: bool = True,
) -> tuple[list[PreparedExample], dict[str, Any]]:
    """Tokenize pairs, truncate to the configured length, and report dataset stats."""
    if max_seq_len <= 0:
        raise DatasetFormatError("Max sequence length must be greater than zero.")
    if not pairs:
        raise DatasetFormatError("No prompt/response pairs were provided.")

    examples: list[PreparedExample] = []
    original_lengths: list[int] = []
    truncated_count = 0
    previews: list[dict[str, str]] = []
    for item_id, pair in enumerate(pairs, start=1):
        input_ids, prompt_length = _tokenize_conversation(
            tokenizer, pair.prompt, pair.response
        )
        original_lengths.append(len(input_ids))
        if len(input_ids) > max_seq_len:
            truncated_count += 1
            input_ids = input_ids[:max_seq_len]

        labels = list(input_ids)
        if mask_user_prompt:
            mask_end = min(prompt_length, len(labels))
            labels[:mask_end] = [-100] * mask_end
        if not any(label != -100 for label in labels):
            raise DatasetFormatError(
                "An example has no response tokens available for loss after "
                "prompt masking and sequence truncation."
            )

        examples.append(
            PreparedExample(
                input_ids=input_ids,
                labels=labels,
                prompt=pair.prompt,
                response=pair.response,
                item_id=item_id,
            )
        )
        if len(previews) < 3:
            previews.append(
                {
                    "prompt": pair.prompt,
                    "response": pair.response,
                    "formatted": format_conversation(
                        tokenizer, pair.prompt, pair.response
                    ),
                }
            )

    lengths = original_lengths
    stats: dict[str, Any] = {
        "pair_count": len(examples),
        "min_tokens": min(lengths),
        "avg_tokens": round(sum(lengths) / len(lengths), 2),
        "max_tokens": max(lengths),
        "truncated_count": truncated_count,
        "max_seq_len": max_seq_len,
        "warnings": (
            [
                f"{truncated_count} example(s) exceed max_seq_len={max_seq_len} "
                "and will be truncated."
            ]
            if truncated_count
            else []
        ),
        "previews": previews,
    }
    return examples, stats
