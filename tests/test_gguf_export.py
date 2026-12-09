"""Tests for GGUF export input validation and local tool discovery."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as app_module
from app import _gguf_quantizations, _gguf_tools, app


class GgufExportTests(unittest.TestCase):
    """Verify accepted GGUF variants and llama.cpp tool lookup."""

    def test_quantizations_are_validated_and_deduplicated(self):
        """Quantization names are upper-cased, deduplicated in order, and validated."""
        self.assertEqual(
            _gguf_quantizations(["q8_0", "Q4_K_M", "Q8_0"]),
            ["Q8_0", "Q4_K_M"],
        )
        with self.assertRaises(ValueError):
            _gguf_quantizations([])
        with self.assertRaises(ValueError):
            _gguf_quantizations(["Q3_K_M"])

    def test_tool_lookup_requires_quantizer_only_for_quantized_formats(self):
        """F16 needs only the converter; quantized formats also need llama-quantize."""
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            converter = root / "convert_hf_to_gguf.py"
            converter.write_text("# test converter", encoding="utf-8")
            converter_path, quantizer_path = _gguf_tools(root, ["F16"])
            self.assertEqual(converter_path, converter.resolve())
            self.assertIsNone(quantizer_path)

            quantizer = root / "build" / "bin" / "llama-quantize.exe"
            quantizer.parent.mkdir(parents=True)
            quantizer.write_text("", encoding="utf-8")
            converter_path, quantizer_path = _gguf_tools(root, ["Q8_0"])
            self.assertEqual(converter_path, converter.resolve())
            self.assertEqual(quantizer_path, quantizer.resolve())

    def test_missing_converter_has_actionable_error(self):
        """A missing convert_hf_to_gguf.py raises an error that names the file."""
        with tempfile.TemporaryDirectory() as temporary_dir:
            with self.assertRaisesRegex(ValueError, "convert_hf_to_gguf.py"):
                _gguf_tools(temporary_dir, ["F16"])

    def test_controls_offer_multiple_quantizations_and_q8_default(self):
        """The page offers several quantizations with Q8_0 checked by default."""
        response = app.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="export-gguf-button"', response.data)
        self.assertIn(b'value="Q8_0" checked', response.data)
        self.assertIn(b'value="Q4_K_M"', response.data)

    def test_f16_export_runs_converter_and_restores_adapter(self):
        """An F16 export replaces the target file and reloads the adapter backup."""
        class FakeEngine:
            """Minimal engine stand-in that records the adapter restore call."""

            adapter_kind = "torch"
            adapter_name = "test-run"
            model_path = "local-model"
            local_files_only = True
            rank = 8
            alpha = 16
            dropout = 0.05
            target_modules = ["q_proj"]

            def save_adapter(self, output_dir):
                """Create the adapter backup folder."""
                Path(output_dir).mkdir()

            def merge_adapter(self, output_dir, strength):
                """Create the merged-model folder."""
                Path(output_dir).mkdir()

            def close(self):
                """Accept the engine release call."""

            def configure_adapter(self, **settings):
                """Record the settings used to restore the adapter."""
                self.restored_settings = settings

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            export_dir = root / "exports"
            export_dir.mkdir()
            converter = root / "convert_hf_to_gguf.py"
            converter.write_text(
                "import pathlib, sys\n"
                "output = pathlib.Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
                "output.write_bytes(b'GGUF test data')\n",
                encoding="utf-8",
            )
            target = export_dir / "sample-F16.gguf"
            target.touch()
            engine = FakeEngine()

            with (
                patch.object(app_module, "GGUF_EXPORTS_DIR", export_dir),
                patch.object(app_module, "_engine", engine),
                patch.object(
                    app_module,
                    "_engine_key",
                    ("local-model", True, "cpu", "float32"),
                ),
                patch.object(app_module, "_worker", None),
                patch.object(app_module, "_get_engine", return_value=engine),
            ):
                app_module._run_gguf_export(
                    "sample", ["F16"], 1.0, converter, None, [target]
                )

            self.assertEqual(target.read_bytes(), b"GGUF test data")
            self.assertEqual(
                Path(engine.restored_settings["adapter_path"]).name,
                "adapter-backup",
            )


if __name__ == "__main__":
    unittest.main()
