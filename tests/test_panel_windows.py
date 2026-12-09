"""Tests for rendering detachable utility panels in separate browser windows."""

import unittest

from pathlib import Path

from app import _settings_from_payload, app


class PanelWindowTests(unittest.TestCase):
    """Verify valid panel-window rendering and rejection of unknown panel IDs."""

    def setUp(self):
        """Create a Flask test client for each test."""
        self.client = app.test_client()

    def test_root_page_has_no_detached_panel(self):
        """The normal workbench renders without a panel-window mode."""
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"<body>", response.data)
        self.assertIn(b'id="lr-schedule"', response.data)
        self.assertIn(b'id="merge-strength"', response.data)
        self.assertIn(b'id="gradient-chart"', response.data)

    def test_settings_validation_for_new_weight_knobs(self):
        """Backend settings validation accepts and bounds new training knobs."""
        model_dir = Path("models/Qwen2.5-0.5B-Instruct").resolve()
        valid = _settings_from_payload(
            {
                "model_path": str(model_dir),
                "target_modules": ["q_proj"],
                "lr_schedule": "linear",
                "min_lr_ratio": 0.2,
                "max_grad_norm": 0.5,
                "seed": 123,
                "save_best_checkpoint": False,
            }
        )
        self.assertEqual(valid["lr_schedule"], "linear")
        self.assertEqual(valid["seed"], 123)
        self.assertFalse(valid["save_best_checkpoint"])

        with self.assertRaises(ValueError):
            _settings_from_payload(
                {
                    "model_path": str(model_dir),
                    "target_modules": ["q_proj"],
                    "lr_schedule": "exponential",
                }
            )

    def test_valid_panel_is_rendered_in_window_mode(self):
        """A known panel ID is exposed to the UI for panel-only styling."""
        response = self.client.get("/?panel=telemetry-panel")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<body data-panel-window="telemetry-panel">', response.data)

    def test_unknown_panel_is_not_rendered(self):
        """Unknown panel IDs are rejected instead of reflected into the page."""
        response = self.client.get("/?panel=unknown-panel")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
