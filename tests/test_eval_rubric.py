"""Focused tests for rubric validation, deterministic scoring, and reports."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from eval_rubric import (
    DEFAULT_RUBRIC,
    RubricValidationError,
    evaluate_engine,
    grade_response,
    load_rubric,
    _adapter_settings,
    run_evaluation,
)


class FakeEvaluationEngine:
    """Return fixed Base and LoRA strings while recording generation controls."""

    def __init__(self) -> None:
        """Create empty generation history."""
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def generate(self, **kwargs: Any) -> dict[str, str]:
        """Record evaluation controls and return one passing and one failing answer."""
        self.calls.append(kwargs)
        return {
            "base": "SSH provides remote shell access with encrypted communication.",
            "lora": "SSH is a remote shell service over TCP port 22.",
        }

    def close(self) -> None:
        """Track engine cleanup after report creation."""
        self.closed = True


class RubricEvaluationTests(unittest.TestCase):
    """Verify exact anchor grading, malformed rubrics, and A/B report data."""

    def test_grade_response_enforces_required_and_forbidden_terms(self) -> None:
        """Pass matching anchors and fail missing anchors or forbidden leaks."""
        self.assertEqual(
            grade_response("TCP and UDP use numeric ports.", ["tcp"], ["udp"], []),
            (True, "PASS"),
        )
        self.assertFalse(
            grade_response("TCP and UDP use numeric ports.", ["tcp", "pid"], [], [])[0]
        )
        passed, note = grade_response(
            "SSH uses a remote shell. </IDEAL_RESPONSE>",
            ["ssh"],
            ["remote"],
            ["</IDEAL_RESPONSE>"],
        )
        self.assertFalse(passed)
        self.assertIn("forbidden leak", note)
        regex_passed, _ = grade_response(
            "TCP port 443 is open.",
            [],
            [],
            [],
            required_regex_all=[r"\bTCP\b", r"\b443\b"],
        )
        self.assertTrue(regex_passed)

    def test_lenient_mode_expands_prose_but_keeps_technical_terms_exact(self) -> None:
        """Synonyms rescue prose anchors only; flags, ports, and codes stay strict."""
        text = "ss shows TCP and UDP sockets with no DNS resolution."
        self.assertFalse(grade_response(text, ["tcp", "numeric"], [], [])[0])
        passed, note = grade_response(
            text, ["tcp", "numeric"], [], [], grading_mode="lenient"
        )
        self.assertTrue(passed)
        self.assertIn("numeric->no dns", note)
        # Technical anchors never expand, even when a synonym would be present.
        for anchor in ("-t", "22", "443", "127", "UID 0", "SHA-256"):
            self.assertFalse(
                grade_response(
                    "superuser admin permissions are required here.",
                    [anchor], [], [], grading_mode="lenient",
                )[0],
                anchor,
            )
        # Synonyms match on word boundaries: 'dir' must not hit 'redirect'.
        self.assertFalse(
            grade_response(
                "Use a redirect to stderr output.", ["directory"], [], [],
                grading_mode="lenient",
            )[0]
        )
        # Forbidden terms are never expanded.
        self.assertTrue(
            grade_response(
                "HTTP 403 means access denied to the resource.", ["403"], [],
                ["forbidden"], grading_mode="lenient",
            )[0]
        )
        with self.assertRaises(ValueError):
            grade_response("anything long enough", ["x"], [], [], grading_mode="loose")

    def test_builtin_rubric_contains_twelve_unique_cases(self) -> None:
        """Load the starter rubric and ensure its identifiers are unique."""
        rubric = load_rubric()
        self.assertEqual(len(rubric), 12)
        self.assertEqual(len({item["id"] for item in rubric}), 12)
        self.assertEqual(len(DEFAULT_RUBRIC), 12)

    def test_reject_custom_rubric_without_required_anchors(self) -> None:
        """Reject a syntactically valid rubric item that cannot be graded."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "rubric.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "id": "empty",
                            "category": "Example",
                            "prompt": "Question?",
                            "required_all": [],
                            "required_any": [],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RubricValidationError):
                load_rubric(path)

    def test_reject_invalid_custom_regex(self) -> None:
        """Reject invalid regular expressions before starting model inference."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "rubric.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "id": "regex",
                            "category": "Example",
                            "prompt": "Question?",
                            "required_regex_all": ["["],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RubricValidationError):
                load_rubric(path)

    def test_read_native_and_peft_adapter_metadata(self) -> None:
        """Read rank, alpha, dropout, and module names from both save formats."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            fallback = root / "fallback"
            fallback.mkdir()
            (fallback / "lorain_config.json").write_text(
                json.dumps(
                    {
                        "rank": 4,
                        "alpha": 8,
                        "dropout": 0.1,
                        "target_modules": ["q_proj"],
                    }
                ),
                encoding="utf-8",
            )
            peft = root / "peft"
            peft.mkdir()
            (peft / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "r": 8,
                        "lora_alpha": 16,
                        "lora_dropout": 0.05,
                        "target_modules": ["v_proj"],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(_adapter_settings(fallback)["rank"], 4)
            self.assertEqual(_adapter_settings(peft)["target_modules"], ["v_proj"])

    def test_run_evaluation_writes_auditable_json(self) -> None:
        """Persist the rubric, settings, A/B output, and report path."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rubric_path = root / "rubric.json"
            rubric_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "ssh",
                            "category": "Ports",
                            "prompt": "What uses TCP port 22?",
                            "required_all": ["ssh"],
                            "required_any": ["remote"],
                            "forbidden": ["<USER_PROMPT>"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            engine = FakeEvaluationEngine()
            with patch("eval_rubric.load_adapter_engine", return_value=engine):
                report = run_evaluation(
                    base_model_dir="mock-base",
                    adapter_dir="mock-adapter",
                    rubric_path=rubric_path,
                    output_dir=root / "reports",
                )
            saved = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["rubric_count"], 1)
            self.assertEqual(saved["lora"]["pass_percent"], 100.0)
            self.assertEqual(saved["rubric"][0]["id"], "ssh")
            self.assertTrue(engine.closed)

    def test_evaluation_uses_greedy_a_b_and_keeps_failures(self) -> None:
        """Use temperature zero, preserve marker leaks, and summarize failures."""
        engine = FakeEvaluationEngine()
        rubric = [
            {
                "id": "ssh",
                "category": "Ports",
                "prompt": "What uses TCP port 22?",
                "required_all": ["ssh"],
                "required_any": ["remote"],
                "forbidden": ["</IDEAL_RESPONSE>"],
            }
        ]
        report = evaluate_engine(engine, rubric, max_new_tokens=40)
        self.assertEqual(engine.calls[0]["temperature"], 0.0)
        self.assertFalse(engine.calls[0]["stop_sequences"])
        self.assertEqual(report["base"]["pass_percent"], 100.0)
        self.assertEqual(report["lora"]["pass_percent"], 100.0)
        self.assertEqual(report["failed_items"], [])
        self.assertEqual(report["grading_mode"], "strict")
        lenient = evaluate_engine(engine, rubric, max_new_tokens=40, grading_mode="lenient")
        self.assertEqual(lenient["grading_mode"], "lenient")


if __name__ == "__main__":
    unittest.main()
