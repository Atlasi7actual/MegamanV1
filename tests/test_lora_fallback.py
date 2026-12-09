"""Focused tests for the native PyTorch LoRA linear wrapper."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from torch import nn

    from lora_engine import LoRAEngine, LoRALinear, _merge_fallback_layers
except ImportError as exc:
    raise unittest.SkipTest(f"PyTorch is required for fallback math tests: {exc}") from exc


class LinearContainer(nn.Module):
    """Minimal model container used to verify standalone fallback merging."""

    def __init__(self) -> None:
        """Create a single target projection."""
        super().__init__()
        self.proj = nn.Linear(3, 4)


class LoRAFallbackTests(unittest.TestCase):
    """Check zero-init behavior and equivalent merged output."""

    def test_zero_initialized_adapter_matches_base(self) -> None:
        """A zero-initialized B matrix must preserve the base projection output."""
        base = nn.Linear(3, 4)
        layer = LoRALinear(base, rank=2, alpha=4, dropout=0)
        inputs = torch.randn(2, 3)
        torch.testing.assert_close(layer(inputs), base(inputs))

    def test_merge_unwraps_to_standalone_linear(self) -> None:
        """Merging must preserve output and restore the original module shape."""
        model = LinearContainer()
        model.proj = LoRALinear(model.proj, rank=2, alpha=4, dropout=0)
        inputs = torch.randn(2, 3)
        with torch.no_grad():
            model.proj.lora_B.fill_(0.1)
        expected = model.proj(inputs)
        _merge_fallback_layers(model)
        self.assertIsInstance(model.proj, nn.Linear)
        torch.testing.assert_close(model.proj(inputs), expected)

    def test_merge_respects_custom_strength(self) -> None:
        """Merging with a custom strength must scale the folded LoRA update."""
        model = LinearContainer()
        base_weight = model.proj.weight.detach().clone()
        model.proj = LoRALinear(model.proj, rank=2, alpha=4, dropout=0)
        with torch.no_grad():
            model.proj.lora_A.fill_(0.25)
            model.proj.lora_B.fill_(0.2)
            expected_delta = (model.proj.lora_B @ model.proj.lora_A) * (4 / 2) * 0.5
        _merge_fallback_layers(model, strength=0.5)
        self.assertIsInstance(model.proj, nn.Linear)
        torch.testing.assert_close(model.proj.weight, base_weight + expected_delta)

    def test_lr_schedule_modes(self) -> None:
        """Warmup and cosine/linear/constant schedules must stay within bounds."""
        base_lr = 1e-3
        self.assertAlmostEqual(
            LoRAEngine._compute_lr(base_lr, 0, 10, 2, "cosine", 0.1), 5e-4
        )
        self.assertAlmostEqual(
            LoRAEngine._compute_lr(base_lr, 2, 10, 2, "cosine", 0.1), base_lr
        )
        self.assertAlmostEqual(
            LoRAEngine._compute_lr(base_lr, 10, 10, 2, "cosine", 0.1), 1e-4
        )
        self.assertAlmostEqual(
            LoRAEngine._compute_lr(base_lr, 6, 10, 2, "linear", 0.2), 6e-4
        )
        self.assertAlmostEqual(
            LoRAEngine._compute_lr(base_lr, 9, 10, 2, "constant", 0.1), base_lr
        )

    def test_validation_loss_is_weighted_by_unmasked_shifted_tokens(self) -> None:
        """Validation loss must be the label-count-weighted mean of batch losses.

        Note: _validation_pass weights by ``labels.ne(-100)`` over the whole row,
        not the shifted ``labels[:, 1:]``. The two agree whenever position 0 is
        masked, which is always true with prompt masking on. This test
        only covers that case.
        """
        class FakeModel:
            """Return preset losses (2.0 then 4.0) with no logits."""

            def __init__(self):
                """Queue the per-batch losses."""
                self.losses = iter([2.0, 4.0])

            def eval(self):
                """Accept the engine's eval-mode switch."""

            def train(self):
                """Accept the engine's train-mode switch."""

            def __call__(self, **batch):
                """Return the next preset loss."""
                return SimpleNamespace(loss=torch.tensor(next(self.losses)))

        engine = object.__new__(LoRAEngine)
        engine.model = FakeModel()
        batches = [
            {"labels": torch.tensor([[-100, 1, 1]])},
            {"labels": torch.tensor([[-100, 1, 1, 1, 1, 1, 1]])},
        ]
        with patch("lora_engine._collate", side_effect=batches):
            loss = engine._evaluate([object(), object()], batch_size=1)

        self.assertAlmostEqual(loss, 3.5)

    def test_validation_pass_reports_shifted_token_accuracy(self) -> None:
        """Token accuracy compares logits[t] with labels[t+1] and skips -100."""
        vocab = 5
        # Sequence labels: [-100, 2, 3, 4]. Supervised shifted targets: 2, 3, 4.
        # Predictions at positions 0..2 are 2, 3, 1, so 2 of 3 are correct.
        logits = torch.zeros(1, 4, vocab)
        for position, token in enumerate([2, 3, 1, 0]):
            logits[0, position, token] = 10.0

        class FakeModel:
            """Return a fixed loss with hand-built one-hot logits."""

            def eval(self):
                """Accept the engine's eval-mode switch."""

            def train(self):
                """Accept the engine's train-mode switch."""

            def __call__(self, **batch):
                """Return the fixed loss and logits."""
                return SimpleNamespace(loss=torch.tensor(1.0), logits=logits)

        engine = object.__new__(LoRAEngine)
        engine.model = FakeModel()
        batch = {"labels": torch.tensor([[-100, 2, 3, 4]])}
        with patch("lora_engine._collate", return_value=batch):
            loss, accuracy = engine._validation_pass([object()], batch_size=1)
        self.assertAlmostEqual(loss, 1.0)
        self.assertAlmostEqual(accuracy, 200.0 / 3.0)

    def test_zero_grad_modules_are_counted_per_projection(self) -> None:
        """A module is zero-gradient only when all of its LoRA parameters are."""
        model = nn.Module()
        model.q_proj = LoRALinear(nn.Linear(3, 4), rank=2, alpha=4, dropout=0)
        model.v_proj = LoRALinear(nn.Linear(3, 4), rank=2, alpha=4, dropout=0)
        # q_proj: A has zero grad but B does not (normal first step) -> flowing.
        model.q_proj.lora_A.grad = torch.zeros_like(model.q_proj.lora_A)
        model.q_proj.lora_B.grad = torch.ones_like(model.q_proj.lora_B)
        # v_proj: no gradients at all -> zero-gradient module.
        self.assertEqual(LoRAEngine._count_zero_grad_modules(model), (1, 2))

    def test_diagnostic_fields_format_rates_and_perplexity(self) -> None:
        """Diagnostics expose PPL from loss, clip percentage, and None when off."""
        fields = LoRAEngine._diagnostic_fields(
            {
                "best_val_loss": 0.0,
                "best_val_step": 130,
                "overfit_delta": 0.12,
                "clipped_steps": 25,
                "clip_steps_total": 135,
                "zero_grad_modules": 0,
                "lora_module_count": 56,
                "val_token_acc": 91.5,
            }
        )
        self.assertAlmostEqual(fields["best_val_ppl"], 1.0)
        self.assertEqual(fields["best_val_step"], 130)
        self.assertAlmostEqual(fields["clip_rate"], 100.0 * 25 / 135)
        disabled = LoRAEngine._diagnostic_fields(
            {**fields, "best_val_loss": None, "clipped_steps": 0, "clip_steps_total": 0}
        )
        self.assertIsNone(disabled["best_val_ppl"])
        self.assertIsNone(disabled["clip_rate"])

    def test_summarize_gradients_and_snapshot_restore(self) -> None:
        """Gradient summaries and weight snapshots must preserve LoRA state."""
        summary = LoRAEngine._summarize_gradients(
            {"layer.0.lora_A": 3.0, "layer.0.lora_B": 4.0}
        )
        self.assertAlmostEqual(summary["lora_a"], 3.0)
        self.assertAlmostEqual(summary["lora_b"], 4.0)
        self.assertAlmostEqual(summary["total"], 5.0)
        self.assertAlmostEqual(summary["max"], 4.0)

        engine = object.__new__(LoRAEngine)
        engine.model = LinearContainer()
        engine.model.proj = LoRALinear(engine.model.proj, rank=2, alpha=4, dropout=0)
        with torch.no_grad():
            engine.model.proj.lora_B.fill_(0.25)
        snapshot = engine._snapshot_adapter_state()
        with torch.no_grad():
            engine.model.proj.lora_B.fill_(0.9)
        engine._restore_adapter_state(snapshot)
        torch.testing.assert_close(
            engine.model.proj.lora_B, torch.full_like(engine.model.proj.lora_B, 0.25)
        )


if __name__ == "__main__":
    unittest.main()
