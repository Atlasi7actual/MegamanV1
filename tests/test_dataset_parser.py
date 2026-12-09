"""Focused tests for tagged corpus parsing and prompt-loss preparation."""

import unittest

from dataset_parser import (
    DatasetFormatError,
    parse_tagged_text,
    prepare_examples,
)


class WhitespaceTokenizer:
    """Provide deterministic word-level tokenization for parser unit tests."""

    chat_template = None

    def __init__(self) -> None:
        """Create a stable vocabulary for input strings."""
        self.vocabulary: dict[str, int] = {}

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        """Return deterministic ids for whitespace-separated tokens."""
        words = text.split()
        return {
            "input_ids": [
                self.vocabulary.setdefault(word, len(self.vocabulary) + 1)
                for word in words
            ]
        }


class DatasetParserTests(unittest.TestCase):
    """Verify valid parsing, malformed pairs, prompt masking, and truncation."""

    def test_parse_multiple_tagged_pairs(self) -> None:
        """Parse repeated user/response blocks into ordered examples."""
        pairs = parse_tagged_text(
            "<USER_PROMPT>first question</USER_PROMPT>"
            "<IDEAL_RESPONSE>first answer</IDEAL_RESPONSE>\n"
            "<USER_PROMPT>second question</USER_PROMPT>"
            "<IDEAL_RESPONSE>second answer</IDEAL_RESPONSE>"
        )
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[1].prompt, "second question")

    def test_reject_unmatched_or_empty_blocks(self) -> None:
        """Reject incomplete tags and structurally empty examples."""
        with self.assertRaises(DatasetFormatError):
            parse_tagged_text("<USER_PROMPT>question</USER_PROMPT>")
        with self.assertRaises(DatasetFormatError):
            parse_tagged_text(
                "<USER_PROMPT> </USER_PROMPT>"
                "<IDEAL_RESPONSE>answer</IDEAL_RESPONSE>"
            )

    def test_mask_prompt_and_report_truncation(self) -> None:
        """Mask prefix labels while retaining a response and length warning."""
        tokenizer = WhitespaceTokenizer()
        pairs = parse_tagged_text(
            "<USER_PROMPT>one two</USER_PROMPT>"
            "<IDEAL_RESPONSE>three four five</IDEAL_RESPONSE>"
        )
        examples, stats = prepare_examples(pairs, tokenizer, max_seq_len=5)
        self.assertEqual(len(examples[0].input_ids), 5)
        self.assertEqual(examples[0].labels[:3], [-100, -100, -100])
        self.assertEqual(stats["truncated_count"], 1)
        self.assertTrue(stats["warnings"])

    def test_prepared_examples_keep_stable_item_ids(self) -> None:
        """Assign ordered item IDs so live training events identify corpus examples."""
        pairs = parse_tagged_text(
            "<USER_PROMPT>first question</USER_PROMPT>"
            "<IDEAL_RESPONSE>first answer</IDEAL_RESPONSE>\n"
            "<USER_PROMPT>second question</USER_PROMPT>"
            "<IDEAL_RESPONSE>second answer</IDEAL_RESPONSE>"
        )
        examples, _ = prepare_examples(pairs, WhitespaceTokenizer(), max_seq_len=20)
        self.assertEqual([example.item_id for example in examples], [1, 2])

    def test_reject_truncation_without_response_target(self) -> None:
        """Fail if truncation removes all response labels under prompt masking."""
        tokenizer = WhitespaceTokenizer()
        pairs = parse_tagged_text(
            "<USER_PROMPT>one two three</USER_PROMPT>"
            "<IDEAL_RESPONSE>four five</IDEAL_RESPONSE>"
        )
        with self.assertRaises(DatasetFormatError):
            prepare_examples(pairs, tokenizer, max_seq_len=3)


if __name__ == "__main__":
    unittest.main()
