"""Flask application and background worker for the local LoRain Workbench."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    stream_with_context,
)

from dataset_parser import DatasetFormatError, prepare_examples, read_tagged_file
from eval_rubric import (
    GRADING_MODES,
    RubricValidationError,
    load_rubric,
    run_evaluation,
)
from lora_engine import LoRAEngine, reclaim_cpp_ram


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ADAPTERS_DIR = ROOT / "adapters"
MERGED_DIR = ROOT / "merged_models"
GGUF_EXPORTS_DIR = ROOT / "gguf_exports"
EVAL_REPORTS_DIR = ROOT / "eval_reports"
EVAL_RUBRICS_DIR = ROOT / "eval_rubrics"
RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# Per-run summary written next to every saved adapter. It must NOT be named
# lorain_config.json, because that file's presence marks a folder as the
# fallback (non-PEFT) adapter format throughout app.py and lora_engine.py.
TRAINING_RUN_METADATA = "training_run.json"
# Diagnostic readout keys emitted by LoRAEngine.train (see
# LoRAEngine._diagnostic_fields). They are cleared at the start of each run so
# the UI never shows the previous run's values.
DIAGNOSTIC_FIELDS = (
    "best_val_ppl",
    "best_val_step",
    "overfit_delta",
    "clip_rate",
    "clipped_steps",
    "clip_steps_total",
    "zero_grad_modules",
    "lora_module_count",
    "val_token_acc",
)
GGUF_QUANTIZATIONS = {"F16", "Q4_K_M", "Q5_K_M", "Q8_0"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

# Hostnames the workbench answers to. Anything else in the Host header means the
# request came through a DNS-rebinding domain and is refused.
LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


@app.before_request
def _guard_local_requests() -> Any:
    """Refuse requests that a web page in the user's browser could forge.

    Binding to 127.0.0.1 keeps the network out, but any site open in the same
    browser can still send requests to localhost. Four checks close that gap:

    1. **Host allowlist (every request).** Blocks DNS rebinding, where an
       attacker's domain is re-pointed at 127.0.0.1 so the page becomes
       "same-origin" with the workbench.
    2. **Origin must equal this server (state-changing requests).** Browsers
       always send Origin on cross-site POSTs; ``null`` and foreign origins are
       refused. Requests without Origin (curl, tests) are allowed.
    3. **Sec-Fetch-Site must not be cross-site/same-site.** Modern browsers
       set this header and it cannot be forged by page scripts.
    4. **JSON Content-Type required.** A cross-site ``application/json`` POST
       triggers a CORS preflight that this app never approves, so only
       same-origin pages can send one. ``text/plain`` and form posts, which
       skip preflight, are refused with 415.

    Returns ``None`` to continue, or a JSON error response.
    """
    hostname = urlsplit(f"//{request.host}").hostname
    if hostname not in LOCAL_HOSTNAMES:
        return jsonify({"ok": False, "error": "Unrecognized Host header."}), 403
    if request.method in SAFE_METHODS:
        return None
    origin = request.headers.get("Origin")
    if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
        return jsonify({"ok": False, "error": "Cross-origin request refused."}), 403
    if request.headers.get("Sec-Fetch-Site", "").lower() in {"cross-site", "same-site"}:
        return jsonify({"ok": False, "error": "Cross-site request refused."}), 403
    if not request.is_json:
        return (
            jsonify({"ok": False, "error": "Requests must use Content-Type: application/json."}),
            415,
        )
    return None


def _reject_network_path(raw_path: str, label: str) -> None:
    """Refuse UNC/network-share paths (``\\\\host\\share`` or ``//host/share``).

    Request data must not be able to point the workbench at files on another
    machine. That matters most for the llama.cpp folder, whose
    ``convert_hf_to_gguf.py`` gets executed. Mapped drive letters such as
    ``Z:\\`` are still accepted, because only the local user can create them.
    """
    if raw_path.strip().replace("/", "\\").startswith("\\\\"):
        raise ValueError(f"{label} must be a local folder, not a network share path.")

_state_lock = threading.RLock()
_engine_lock = threading.RLock()
_events_condition = threading.Condition()
_event_history: deque[dict[str, Any]] = deque(maxlen=400)
_engine: LoRAEngine | None = None
_engine_key: tuple[str, bool, str, str] | None = None
_worker: threading.Thread | None = None
_stop_event = threading.Event()
# Cooperative cancellation for rubric evaluation, checked between rubric items.
_eval_stop_event = threading.Event()
_status: dict[str, Any] = {
    "state": "idle",
    "step": 0,
    "epoch": 0,
    "epochs": 0,
    "progress": 0.0,
    "logs": [],
    "model_connection": "disconnected",
    "connected_model": "",
    "model_device": "",
    "model_precision": "",
    "model_connected_at": None,
    "model_error": "",
    "export_state": "idle",
    "export_progress": 0.0,
    "export_message": "",
}


def _emit(event: dict[str, Any]) -> None:
    """Append a sequenced event and wake all streaming clients."""
    with _events_condition:
        event = dict(event)
        event["id"] = (_event_history[-1]["id"] + 1) if _event_history else 1
        event["timestamp"] = time.time()
        _event_history.append(event)
        _events_condition.notify_all()


def _log(message: str, level: str = "info") -> None:
    """Add an activity-log entry to the shared status and event stream."""
    entry = {"time": time.strftime("%H:%M:%S"), "message": message, "level": level}
    with _state_lock:
        logs = _status.setdefault("logs", [])
        logs.append(entry)
        del logs[:-200]
    _emit({"type": "log", **entry})


def _safe_run_name(value: Any) -> str:
    """Validate a run name before using it as a directory component."""
    name = str(value or "").strip()
    if not RUN_NAME_PATTERN.fullmatch(name) or name in {".", ".."}:
        raise ValueError(
            "Run names must be 1-64 letters, numbers, dots, underscores, or hyphens."
        )
    return name


def _gguf_quantizations(value: Any) -> list[str]:
    """Validate the requested GGUF variants and preserve their requested order."""
    if not isinstance(value, list) or not value:
        raise ValueError("Select at least one GGUF quantization.")
    quantizations = list(dict.fromkeys(str(item).upper() for item in value))
    unsupported = sorted(set(quantizations) - GGUF_QUANTIZATIONS)
    if unsupported:
        raise ValueError(
            "Unsupported GGUF quantization(s): "
            + ", ".join(unsupported)
            + ". Choose F16, Q4_K_M, Q5_K_M, or Q8_0."
        )
    return quantizations


def _gguf_tools(
    llama_cpp_path: Any, quantizations: list[str]
) -> tuple[Path, Path | None]:
    """Find the llama.cpp converter and, when needed, its quantizer executable."""
    configured_path = str(llama_cpp_path or os.environ.get("LLAMA_CPP_DIR", "")).strip()
    # The converter found here gets executed, so a network share is never accepted.
    _reject_network_path(configured_path, "llama.cpp folder")
    root = Path(configured_path).expanduser() if configured_path else None
    if root is not None and (not root.is_dir()):
        raise ValueError(f"llama.cpp folder does not exist: {root}")

    converter_candidates = (
        [root / "convert_hf_to_gguf.py"] if root is not None else []
    )
    converter_on_path = shutil.which("convert_hf_to_gguf.py")
    if converter_on_path:
        converter_candidates.append(Path(converter_on_path))
    converter = next(
        (candidate.resolve() for candidate in converter_candidates if candidate.is_file()),
        None,
    )
    if converter is None:
        raise ValueError(
            "Could not find convert_hf_to_gguf.py. Set the llama.cpp folder in "
            "Controls or define LLAMA_CPP_DIR."
        )

    if set(quantizations) == {"F16"}:
        return converter, None

    quantizer_candidates: list[Path] = []
    if root is not None:
        quantizer_candidates.extend(
            root / relative
            for relative in (
                "llama-quantize.exe",
                "llama-quantize",
            )
        )
        quantizer_candidates.extend(
            root / "build" / "bin" / filename
            for filename in ("llama-quantize.exe", "llama-quantize")
        )
        quantizer_candidates.extend(
            root / "build" / "bin" / "Release" / filename
            for filename in ("llama-quantize.exe", "llama-quantize")
        )
    for executable in ("llama-quantize.exe", "llama-quantize"):
        on_path = shutil.which(executable)
        if on_path:
            quantizer_candidates.append(Path(on_path))
    quantizer = next(
        (candidate.resolve() for candidate in quantizer_candidates if candidate.is_file()),
        None,
    )
    if quantizer is None:
        raise ValueError(
            "Could not find llama-quantize. Set the llama.cpp folder in Controls "
            "or add its executable to PATH."
        )
    return converter, quantizer


def _model_path(settings: dict[str, Any]) -> str:
    """Resolve the selected model path or repository id."""
    raw_path = str(settings.get("model_path") or "").strip()
    if not raw_path:
        raise ValueError("Select a model folder or enter a model path.")
    _reject_network_path(raw_path, "Model path")
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = (ROOT / candidate).resolve()
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"Model path is not a folder: {candidate}")
    if candidate.exists():
        return str(candidate)
    if str(settings.get("local_files_only", True)).lower() != "false":
        raise ValueError(
            f"Model folder does not exist: {candidate}. Offline mode only accepts "
            "a downloaded local model folder."
        )
    return raw_path


def _model_settings_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate just the model path, offline policy, device, and precision fields."""
    settings = {
        "model_path": _model_path(payload),
        "local_files_only": bool(payload.get("local_files_only", True)),
        "device_mode": str(payload.get("device_mode", "auto")),
        "precision": str(payload.get("precision", "auto")),
    }
    if settings["device_mode"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device mode must be Auto Detect, CPU, or CUDA.")
    if settings["precision"] not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported precision selection.")
    if settings["device_mode"] == "cpu" and settings["precision"] != "float32":
        raise ValueError("CPU model loading requires float32 precision.")
    if settings["device_mode"] == "cuda" and settings["precision"] == "float32":
        raise ValueError("CUDA model loading requires bfloat16 or float16 precision.")
    return settings


def _saved_adapter_path(adapter_name: Any) -> Path:
    """Resolve a saved adapter folder strictly inside adapters/ and verify its config."""
    name = _safe_run_name(adapter_name)
    candidate = (ADAPTERS_DIR / name).resolve()
    try:
        candidate.relative_to(ADAPTERS_DIR.resolve())
    except ValueError as exc:
        raise ValueError("Selected adapter must be inside adapters/.") from exc
    if not candidate.is_dir() or not (
        (candidate / "adapter_config.json").is_file()
        or (candidate / "lorain_config.json").is_file()
    ):
        raise ValueError(f"Saved adapter '{name}' was not found in adapters/.")
    return candidate


def _corpus_path(filename: Any) -> Path:
    """Resolve a corpus filename strictly inside the workbench data folder."""
    name = str(filename or "").strip()
    if not name:
        raise ValueError("Select a corpus file from data/.")
    candidate = (DATA_DIR / name).resolve()
    try:
        candidate.relative_to(DATA_DIR.resolve())
    except ValueError as exc:
        raise ValueError("Corpus files must be selected from the data/ folder.") from exc
    if not candidate.is_file():
        raise ValueError(f"Corpus file does not exist: {candidate.name}")
    return candidate


def _settings_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize model, adapter, and training settings from JSON."""
    settings = dict(payload)
    settings["model_path"] = _model_path(settings)
    settings["local_files_only"] = bool(settings.get("local_files_only", True))
    settings["device_mode"] = str(settings.get("device_mode", "auto"))
    settings["precision"] = str(settings.get("precision", "auto"))
    settings["rank"] = int(settings.get("rank", 8))
    settings["alpha"] = float(settings.get("alpha", 16))
    settings["dropout"] = float(settings.get("dropout", 0.05))
    settings["target_modules"] = [
        str(value) for value in settings.get("target_modules", [])
    ]
    settings["max_seq_len"] = int(settings.get("max_seq_len", 256))
    settings["epochs"] = int(settings.get("epochs", 3))
    settings["max_steps"] = int(settings.get("max_steps", 0))
    settings["batch_size"] = int(settings.get("batch_size", 2))
    settings["gradient_accumulation_steps"] = int(
        settings.get("gradient_accumulation_steps", 4)
    )
    settings["validation_fraction"] = float(
        settings.get("validation_fraction", 0.15)
    )
    settings["evaluate_every_steps"] = int(
        settings.get("evaluate_every_steps", 10)
    )
    settings["learning_rate"] = float(settings.get("learning_rate", 0.0002))
    settings["lr_schedule"] = str(settings.get("lr_schedule", "cosine"))
    settings["min_lr_ratio"] = float(settings.get("min_lr_ratio", 0.1))
    settings["weight_decay"] = float(settings.get("weight_decay", 0.01))
    settings["warmup_steps"] = int(settings.get("warmup_steps", 10))
    settings["max_grad_norm"] = float(settings.get("max_grad_norm", 1.0))
    settings["seed"] = int(settings.get("seed", 42))
    settings["save_best_checkpoint"] = bool(
        settings.get("save_best_checkpoint", True)
    )
    settings["mask_user_prompt"] = bool(settings.get("mask_user_prompt", True))

    if settings["device_mode"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device mode must be Auto Detect, CPU, or CUDA.")
    if settings["precision"] not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported precision selection.")
    if settings["device_mode"] == "cpu" and settings["precision"] != "float32":
        raise ValueError("CPU training requires float32 precision.")
    if settings["device_mode"] == "cuda" and settings["precision"] == "float32":
        raise ValueError("CUDA mode requires bfloat16 or float16 precision.")
    if settings["rank"] not in {2, 4, 8, 16, 32}:
        raise ValueError("LoRA rank must be one of 2, 4, 8, 16, or 32.")
    if not 4 <= settings["alpha"] <= 128:
        raise ValueError("LoRA alpha must be between 4 and 128.")
    if not 0 <= settings["dropout"] < 1:
        raise ValueError("LoRA dropout must be in the range [0, 1).")
    if not settings["target_modules"]:
        raise ValueError("Select at least one target module.")
    allowed_targets = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    if not set(settings["target_modules"]).issubset(allowed_targets):
        raise ValueError("One or more selected target modules are not supported.")
    if not 8 <= settings["max_seq_len"] <= 32768:
        raise ValueError("Max sequence length must be between 8 and 32768.")
    if not 1 <= settings["epochs"] <= 1000 or settings["max_steps"] < 0:
        raise ValueError("Epochs must be positive and max steps cannot be negative.")
    if not 1 <= settings["batch_size"] <= 256:
        raise ValueError("Batch size must be between 1 and 256.")
    if not 1 <= settings["gradient_accumulation_steps"] <= 1024:
        raise ValueError("Gradient accumulation must be between 1 and 1024.")
    if not 0 <= settings["validation_fraction"] < 1:
        raise ValueError("Validation fraction must be in the range [0, 1).")
    if settings["evaluate_every_steps"] < 0 or settings["warmup_steps"] < 0:
        raise ValueError("Evaluation and warmup steps cannot be negative.")
    if settings["learning_rate"] <= 0 or settings["weight_decay"] < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if settings["lr_schedule"] not in {"cosine", "linear", "constant"}:
        raise ValueError("LR schedule must be cosine, linear, or constant.")
    if not 0.0 <= settings["min_lr_ratio"] <= 1.0:
        raise ValueError("Min LR ratio must be in the range [0, 1].")
    if not 0.0 <= settings["max_grad_norm"] <= 100.0:
        raise ValueError("Max grad norm must be between 0 and 100.")
    if not 0 <= settings["seed"] <= 2_147_483_647:
        raise ValueError("Seed must be between 0 and 2147483647.")
    return settings


def _tokenizer_for(settings: dict[str, Any]) -> Any:
    """Load a tokenizer with the same online/offline policy as the model."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required. Install the packages in requirements.txt."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model_path"],
        local_files_only=settings["local_files_only"],
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _get_engine(settings: dict[str, Any]) -> LoRAEngine:
    """Return a cached base model or load one for the selected model/device."""
    global _engine, _engine_key
    key = (
        settings["model_path"],
        settings["local_files_only"],
        settings["device_mode"],
        settings["precision"],
    )
    loaded_now = False
    with _engine_lock:
        if _engine is None or _engine_key != key:
            if _engine is not None:
                _engine.close()
                _engine = None
                _engine_key = None
            with _state_lock:
                _status.update(
                    {
                        "model_connection": "connecting",
                        "connected_model": "",
                        "requested_model": settings["model_path"],
                        "model_error": "",
                    }
                )
            _log(f"Loading base model: {settings['model_path']}")
            try:
                _engine = LoRAEngine(
                    settings["model_path"],
                    local_files_only=settings["local_files_only"],
                    device_mode=settings["device_mode"],
                    precision=settings["precision"],
                )
                _engine_key = key
                loaded_now = True
            except Exception as exc:
                with _state_lock:
                    _status.update(
                        {
                            "model_connection": "error",
                            "requested_model": "",
                            "model_error": str(exc),
                        }
                    )
                raise
            _log(f"Loaded model on {_engine.device} ({_engine.dtype}).")
        with _state_lock:
            _status.update(
                {
                    "model_connection": "connected",
                    "connected_model": settings["model_path"],
                    "requested_model": "",
                    "model_device": str(_engine.device),
                    "model_precision": str(_engine.dtype),
                    "model_connected_at": (
                        time.time()
                        if loaded_now
                        else _status.get("model_connected_at") or time.time()
                    ),
                    "model_error": "",
                }
            )
        return _engine


def _scan_models() -> list[str]:
    """Find local model directories containing a Hugging Face config file."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    for config_path in MODELS_DIR.rglob("config.json"):
        if any(part.startswith(".") for part in config_path.parts):
            continue
        found.add(config_path.parent.relative_to(ROOT).as_posix())
    return sorted(found)


def _scan_adapters() -> list[dict[str, str]]:
    """Find adapter directories with a recognized saved configuration."""
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    adapters: list[dict[str, str]] = []
    for folder in sorted(ADAPTERS_DIR.iterdir()):
        if not folder.is_dir():
            continue
        if (folder / "adapter_config.json").is_file() or (
            folder / "lorain_config.json"
        ).is_file():
            adapters.append({"name": folder.name, "path": str(folder)})
    return adapters


def _scan_data() -> list[str]:
    """List supported corpus files available inside the data directory."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        path.name
        for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".data"}
    )


def _scan_rubrics() -> list[str]:
    """List local custom JSON rubrics available to the evaluation tab."""
    EVAL_RUBRICS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        path.name
        for path in EVAL_RUBRICS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".json" and not path.name.startswith(".")
    )


def _run_model_connect(settings: dict[str, Any]) -> None:
    """Load the selected base model asynchronously and publish its connection state."""
    global _engine, _engine_key, _worker
    try:
        with _engine_lock:
            if _engine is not None and _engine.adapter_kind is not None:
                _engine.close()
                _engine = None
                _engine_key = None
            _get_engine(settings)
        _log(f"Connected model: {settings['model_path']}.")
        _emit({"type": "status", **_status_copy()})
    except Exception as exc:
        with _state_lock:
            _status.update(
                {
                    "model_connection": "error",
                    "requested_model": "",
                    "model_error": str(exc),
                }
            )
        _log(f"Could not connect model: {exc}", "error")
        _emit({"type": "status", **_status_copy()})
    finally:
        with _state_lock:
            _worker = None


def _update_export_status(state: str, progress: float, message: str) -> None:
    """Publish GGUF export progress to telemetry and connected event clients."""
    with _state_lock:
        _status.update(
            {
                "export_state": state,
                "export_progress": progress,
                "export_message": message,
            }
        )
    _emit({"type": "status", **_status_copy()})


def _run_llama_cpp(command: list[str], operation: str) -> None:
    """Run one llama.cpp command and report its diagnostics on failure."""
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        details = (result.stderr or result.stdout).strip()
        if len(details) > 4000:
            details = details[-4000:]
        raise RuntimeError(
            f"{operation} failed with exit code {result.returncode}."
            + (f"\n{details}" if details else "")
        )


def _run_gguf_export(
    export_name: str,
    quantizations: list[str],
    strength: float,
    converter: Path,
    quantizer: Path | None,
    targets: list[Path],
) -> None:
    """Merge a snapshot of the active adapter, export variants, then restore it."""
    global _engine, _engine_key, _worker
    completed: list[str] = []
    pending_targets = list(targets)
    export_error: Exception | None = None
    restore_error: Exception | None = None
    backup_saved = False
    backup_path: Path | None = None
    engine_settings: dict[str, Any] | None = None
    adapter_settings: dict[str, Any] | None = None
    original_adapter_name: str | None = None

    try:
        GGUF_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".lorain-gguf-", dir=GGUF_EXPORTS_DIR
        ) as temporary_dir:
            staging = Path(temporary_dir)
            backup_path = staging / "adapter-backup"
            merged_path = staging / "merged-model"
            try:
                _update_export_status(
                    "running", 0.05, "Saving the active adapter before export."
                )
                with _engine_lock:
                    if _engine is None or _engine.adapter_kind is None:
                        raise RuntimeError(
                            "Load a trained adapter before exporting a GGUF."
                        )
                    engine = _engine
                    key = _engine_key or (
                        engine.model_path,
                        engine.local_files_only,
                        "auto",
                        "auto",
                    )
                    engine_settings = {
                        "model_path": key[0],
                        "local_files_only": key[1],
                        "device_mode": key[2],
                        "precision": key[3],
                    }
                    adapter_settings = {
                        "rank": engine.rank,
                        "alpha": engine.alpha,
                        "dropout": engine.dropout,
                        "target_modules": list(engine.target_modules),
                    }
                    original_adapter_name = engine.adapter_name
                    engine.save_adapter(backup_path)
                    backup_saved = True
                    _update_export_status(
                        "running", 0.12, "Merging adapter weights into the base model."
                    )
                    engine.merge_adapter(merged_path, strength=strength)
                    engine.close()
                    _engine = None
                    _engine_key = None
                    engine = None

                f16_model = staging / "model-f16.gguf"
                _update_export_status(
                    "running", 0.28, "Converting the merged model to GGUF F16."
                )
                _run_llama_cpp(
                    [
                        sys.executable,
                        str(converter),
                        str(merged_path),
                        "--outfile",
                        str(f16_model),
                        "--outtype",
                        "f16",
                    ],
                    "GGUF conversion",
                )
                if not f16_model.is_file() or f16_model.stat().st_size == 0:
                    raise RuntimeError(
                        "llama.cpp conversion completed without creating a valid F16 GGUF."
                    )

                for index, (quantization, target) in enumerate(
                    zip(quantizations, targets), start=1
                ):
                    if quantization == "F16":
                        staged_output = staging / "F16-output.gguf"
                        shutil.copy2(f16_model, staged_output)
                    else:
                        if quantizer is None:
                            raise RuntimeError(
                                "llama-quantize is required for quantized GGUF output."
                            )
                        staged_output = staging / f"{quantization}.gguf"
                        _run_llama_cpp(
                            [
                                str(quantizer),
                                str(f16_model),
                                str(staged_output),
                                quantization,
                            ],
                            f"{quantization} quantization",
                        )
                    if not staged_output.is_file() or staged_output.stat().st_size == 0:
                        raise RuntimeError(
                            f"{quantization} export did not create a valid GGUF file."
                        )
                    os.replace(staged_output, target)
                    pending_targets.remove(target)
                    completed.append(str(target))
                    progress = 0.30 + 0.65 * index / len(quantizations)
                    _update_export_status(
                        "running",
                        progress,
                        f"Created {target.name} ({index}/{len(quantizations)}).",
                    )
            except Exception as exc:
                export_error = exc
            finally:
                if backup_saved and backup_path is not None:
                    try:
                        _update_export_status(
                            "running", 0.96, "Restoring the active adapter."
                        )
                        with _engine_lock:
                            if _engine is not None:
                                _engine.close()
                            _engine = None
                            _engine_key = None
                            restored_engine = _get_engine(engine_settings or {})
                            restored_engine.configure_adapter(
                                **(adapter_settings or {}),
                                adapter_path=str(backup_path),
                            )
                            restored_engine.adapter_name = original_adapter_name
                    except Exception as exc:
                        restore_error = exc
    except Exception as exc:
        export_error = export_error or exc
    finally:
        for target in pending_targets:
            try:
                target.unlink(missing_ok=True)
            except OSError as exc:
                app.logger.warning("Could not remove incomplete GGUF %s: %s", target, exc)

        message = ""
        if export_error is not None:
            message = f"GGUF export failed: {export_error}"
        if restore_error is not None:
            message = (
                f"{message} Active adapter restoration also failed: {restore_error}"
            ).strip()
        if completed:
            message = (
                f"{message} Completed files: {', '.join(Path(path).name for path in completed)}."
            ).strip()

        if export_error is None and restore_error is None:
            message = f"GGUF files saved: {', '.join(Path(path).name for path in completed)}."
            _update_export_status("completed", 1.0, message)
            _log(message)
        else:
            _update_export_status("error", 1.0, message)
            _log(message, "error")
        with _state_lock:
            _worker = None


def _status_copy() -> dict[str, Any]:
    """Return a thread-safe shallow copy of the current telemetry state."""
    with _state_lock:
        return dict(_status)


def _system_telemetry() -> dict[str, Any]:
    """Collect RAM and optional CUDA memory usage without requiring psutil."""
    telemetry: dict[str, Any] = {}
    try:
        import psutil

        memory = psutil.virtual_memory()
        telemetry["ram_percent"] = memory.percent
        telemetry["ram_used_gb"] = round(memory.used / (1024**3), 2)
    except ImportError:
        telemetry["ram_percent"] = None
        telemetry["ram_used_gb"] = None
    try:
        import torch

        if torch.cuda.is_available():
            telemetry["gpu_allocated_gb"] = round(
                torch.cuda.memory_allocated() / (1024**3), 2
            )
            telemetry["gpu_reserved_gb"] = round(
                torch.cuda.memory_reserved() / (1024**3), 2
            )
        else:
            telemetry["gpu_allocated_gb"] = 0
            telemetry["gpu_reserved_gb"] = 0
    except ImportError:
        telemetry["gpu_allocated_gb"] = None
        telemetry["gpu_reserved_gb"] = None
    return telemetry


def _write_training_run_metadata(
    adapter_dir: Path,
    run_name: str,
    settings: dict[str, Any],
    corpus_path: str,
    result: dict[str, Any],
) -> None:
    """Persist the run summary and final diagnostic readouts beside the adapter.

    Writes ``<adapter>/training_run.json`` for both PEFT and fallback adapters.
    A write failure is logged as a warning and does not fail the run: the
    adapter weights are already safely on disk at this point.
    """
    summary = {
        "format": "lorain-run-v1",
        "run_name": run_name,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model": settings.get("model_path"),
        "corpus": corpus_path,
        "settings": settings,
        "result": {
            key: result.get(key)
            for key in (
                "steps",
                "stopped",
                "train_loss",
                "validation_loss",
                "best_val_loss",
                "best_step",
                "restored_best",
                "parameter_counts",
            )
        },
        "diagnostics": result.get("diagnostics", {}),
    }
    try:
        (adapter_dir / TRAINING_RUN_METADATA).write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
    except OSError as exc:
        _log(f"Could not write {TRAINING_RUN_METADATA}: {exc}", "warning")


def _run_training(settings: dict[str, Any], run_name: str, adapter_path: str | None) -> None:
    """Load data/model, train in a worker thread, and persist the finished adapter."""
    global _engine, _engine_key, _worker
    output_path = ADAPTERS_DIR / run_name
    with _state_lock:
        _status.update(
            {
                "state": "starting",
                "step": 0,
                "epoch": 0,
                "epochs": settings["epochs"],
                "progress": 0.0,
                "run_name": run_name,
                **{field: None for field in DIAGNOSTIC_FIELDS},
            }
        )
    _emit({"type": "status", **_status_copy()})
    try:
        corpus_path = _corpus_path(settings.get("corpus_file"))
        with _engine_lock:
            if _engine is not None and _engine.adapter_kind is not None:
                _engine.close()
                _engine = None
                _engine_key = None
            engine = _get_engine(settings)
            engine.configure_adapter(
                rank=settings["rank"],
                alpha=settings["alpha"],
                dropout=settings["dropout"],
                target_modules=settings["target_modules"],
                adapter_path=adapter_path,
            )
            examples, stats = engine.prepare_dataset(
                str(corpus_path),
                settings["max_seq_len"],
                settings["mask_user_prompt"],
            )
            _log(
                f"Dataset ready: {stats['pair_count']} pairs; "
                f"{stats['truncated_count']} truncated."
            )
            with _state_lock:
                _status.update(
                    {
                        "state": "training",
                        "dataset": stats,
                        "parameter_counts": engine.parameter_counts(),
                        "nodes": engine.model_nodes(),
                    }
                )
            _emit({"type": "status", **_status_copy()})

            def emit_metrics(metrics: dict[str, Any]) -> None:
                """Publish one training step and update the status snapshot."""
                with _state_lock:
                    _status.update(metrics)
                    _status["state"] = "training"
                _emit(metrics)

            result = engine.train(examples, settings, emit_metrics, _stop_event)
            if result.get("restored_best"):
                _log(
                    f"Restored best validation checkpoint from step {result['best_step']} "
                    f"(val_loss={result['best_val_loss']:.4f})."
                )
            saved_path = engine.save_adapter(output_path)
            _write_training_run_metadata(
                Path(saved_path), run_name, settings, str(corpus_path), result
            )
            with _state_lock:
                _status.update(
                    {
                        "state": "stopped" if result["stopped"] else "completed",
                        "progress": 1.0 if not result["stopped"] else _status["progress"],
                        "result": result,
                        "adapter_path": saved_path,
                    }
                )
            _log(
                f"Adapter saved to {saved_path}"
                + (" (stopped safely)." if result["stopped"] else ".")
            )
            _emit({"type": "status", **_status_copy()})
    except Exception as exc:
        with _state_lock:
            _status.update({"state": "error", "error": str(exc)})
        _log(str(exc), "error")
        _emit({"type": "status", **_status_copy()})
    finally:
        _stop_event.clear()
        with _state_lock:
            _worker = None


def _run_rubric_evaluation(
    model_path: str,
    adapter_path: str,
    adapter_name: str,
    rubric_path: str | None,
    local_files_only: bool,
    device_mode: str,
    precision: str,
    max_new_tokens: int,
    grading_mode: str = "strict",
) -> None:
    """Run the deterministic rubric in a worker and publish its saved report."""
    global _worker
    with _state_lock:
        _status.update(
            {
                "state": "evaluating",
                "evaluation_progress": 0.0,
                "evaluation_step": 0,
                "evaluation_total": 0,
                "evaluation_adapter": adapter_name,
                "rubric_report": None,
                "error": None,
                "model_connection": "evaluating",
                "connected_model": "",
                "requested_model": model_path,
            }
        )
    _emit({"type": "status", **_status_copy()})
    try:
        def progress_callback(index: int, total: int, item_id: str) -> None:
            """Publish per-item rubric progress without exposing partial scores."""
            with _state_lock:
                _status.update(
                    {
                        "evaluation_progress": index / max(total, 1),
                        "evaluation_step": index,
                        "evaluation_total": total,
                        "evaluation_item": item_id,
                    }
                )
            _emit(
                {
                    "type": "evaluation_progress",
                    "step": index,
                    "total": total,
                    "item_id": item_id,
                    "progress": index / max(total, 1),
                }
            )

        report = run_evaluation(
            base_model_dir=model_path,
            adapter_dir=adapter_path,
            rubric_path=rubric_path,
            max_new_tokens=max_new_tokens,
            offline_only=local_files_only,
            output_dir=EVAL_REPORTS_DIR,
            progress_callback=progress_callback,
            device_mode=device_mode,
            precision=precision,
            cancel_event=_eval_stop_event,
            grading_mode=grading_mode,
        )
        cancelled = bool(report.get("cancelled"))
        with _state_lock:
            _status.update(
                {
                    "state": "evaluation_stopped" if cancelled else "evaluation_completed",
                    "evaluation_progress": (
                        report["completed_count"] / max(report["rubric_count"], 1)
                    ),
                    "evaluation_stopping": False,
                    "rubric_report": report,
                    "model_connection": "disconnected",
                    "requested_model": "",
                }
            )
        if cancelled:
            _log(
                f"Rubric evaluation stopped after {report['completed_count']}/"
                f"{report['rubric_count']} prompts: LoRA {report['lora']['passed']}/"
                f"{report['lora']['total']} on completed items. "
                f"Partial report saved to {report['report_path']}.",
                "warning",
            )
        else:
            _log(
                f"Rubric evaluation complete: LoRA {report['lora']['passed']}/"
                f"{report['lora']['total']} ({report['lora']['pass_percent']:.1f}%). "
                f"Report saved to {report['report_path']}."
            )
        _emit({"type": "evaluation_complete", "report": report})
        _emit({"type": "status", **_status_copy()})
    except Exception as exc:
        with _state_lock:
            _status.update(
                {
                    "state": "error",
                    "error": str(exc),
                    "model_connection": "disconnected",
                    "requested_model": "",
                }
            )
        _log(f"Rubric evaluation failed: {exc}", "error")
        _emit({"type": "status", **_status_copy()})
    finally:
        _eval_stop_event.clear()
        with _state_lock:
            _status["evaluation_stopping"] = False
            _worker = None
        reclaim_cpp_ram()


@app.get("/")
def index() -> str:
    """Render the workbench or one utility panel in a separate browser window."""
    panel_window = request.args.get("panel", "")
    allowed_panels = {
        "control-rail",
        "validator-panel",
        "telemetry-panel",
        "generator-panel",
    }
    if panel_window and panel_window not in allowed_panels:
        abort(404)
    return render_template("index.html", panel_window=panel_window)


@app.get("/api/bootstrap")
def bootstrap() -> Any:
    """Return initial model, adapter, dataset, and telemetry options."""
    return jsonify(
        {
            "models": _scan_models(),
            "adapters": _scan_adapters(),
            "corpora": _scan_data(),
            "rubrics": _scan_rubrics(),
            "status": _status_copy(),
            "system": _system_telemetry(),
        }
    )


@app.post("/api/scan")
def scan() -> Any:
    """Refresh local model, adapter, corpus, and rubric file lists."""
    return jsonify(
        {
            "models": _scan_models(),
            "adapters": _scan_adapters(),
            "corpora": _scan_data(),
            "rubrics": _scan_rubrics(),
        }
    )


@app.get("/api/adapters")
def list_adapters() -> Any:
    """Rescan adapters/ so newly saved adapters appear without a full folder scan."""
    # Lock-free snapshot: _engine_lock is held for whole training runs and must not
    # block this lightweight listing; reading one reference is atomic in CPython.
    engine = _engine
    active = engine.adapter_name if engine is not None and engine.adapter_kind else None
    source = engine.adapter_source if engine is not None else None
    return jsonify(
        {
            "ok": True,
            "adapters": _scan_adapters(),
            "active_adapter": active,
            "active_adapter_source": source,
        }
    )


@app.post("/api/model/connect")
def connect_model() -> Any:
    """Validate a selected model and start loading it in a background worker."""
    global _worker
    try:
        payload = request.get_json()
        settings = _model_settings_from_payload(payload)

        with _state_lock:
            if _worker is not None and _worker.is_alive():
                raise ValueError(
                    "A training, evaluation, or model connection job is already running."
                )
            _status.update(
                {
                    "model_connection": "connecting",
                    "connected_model": "",
                    "requested_model": settings["model_path"],
                    "model_error": "",
                }
            )
            _worker = threading.Thread(
                target=_run_model_connect,
                args=(settings,),
                daemon=True,
                name=f"lorain-connect-{uuid.uuid4().hex[:8]}",
            )
            _worker.start()
        _emit({"type": "status", **_status_copy()})
        return jsonify(
            {
                "ok": True,
                "state": "connecting",
                "model_path": settings["model_path"],
            }
        ), 202
    except (ValueError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Could not start model connection")
        return jsonify(
            {"ok": False, "error": f"Could not start model connection: {exc}"}
        ), 500


@app.post("/api/validate")
def validate_dataset() -> Any:
    """Validate the selected tagged corpus and return tokenization statistics."""
    try:
        payload = request.get_json()
        settings = _settings_from_payload(payload)
        corpus_path = _corpus_path(payload.get("corpus_file"))
        pairs = read_tagged_file(corpus_path)
        tokenizer = _tokenizer_for(settings)
        examples, stats = prepare_examples(
            pairs,
            tokenizer,
            settings["max_seq_len"],
            settings["mask_user_prompt"],
        )
        return jsonify(
            {
                "ok": True,
                "stats": stats,
                "trainable_examples": len(examples),
                "formatted_preview": stats["previews"][0]["formatted"],
            }
        )
    except (ValueError, DatasetFormatError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Dataset validation failed")
        return jsonify({"ok": False, "error": f"Dataset validation failed: {exc}"}), 500


@app.post("/api/estimate")
def estimate_parameters() -> Any:
    """Estimate LoRA/base parameter counts from the selected model configuration."""
    try:
        payload = request.get_json()
        settings = _settings_from_payload(payload)
        try:
            from transformers import AutoConfig
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required. Install the packages in requirements.txt."
            ) from exc
        config = AutoConfig.from_pretrained(
            settings["model_path"],
            local_files_only=settings["local_files_only"],
        )
        hidden = int(
            getattr(config, "hidden_size", 0)
            or getattr(config, "n_embd", 0)
            or getattr(config, "d_model", 0)
        )
        layers = int(
            getattr(config, "num_hidden_layers", 0)
            or getattr(config, "n_layer", 0)
            or getattr(config, "num_layers", 0)
        )
        intermediate = int(
            getattr(config, "intermediate_size", 0)
            or getattr(config, "n_inner", 0)
            or hidden * 4
        )
        attention_heads = max(
            int(getattr(config, "num_attention_heads", 1) or 1), 1
        )
        kv_heads = int(
            getattr(config, "num_key_value_heads", None) or attention_heads
        )
        if hidden <= 0 or layers <= 0:
            raise ValueError(
                "Could not estimate dimensions from this model configuration."
            )
        kv_width = max(hidden // attention_heads * kv_heads, 1)
        dimensions = {
            "q_proj": (hidden, hidden),
            "k_proj": (hidden, kv_width),
            "v_proj": (hidden, kv_width),
            "o_proj": (hidden, hidden),
            "gate_proj": (hidden, intermediate),
            "up_proj": (hidden, intermediate),
            "down_proj": (intermediate, hidden),
        }
        selected = [
            dimensions[name]
            for name in settings["target_modules"]
            if name in dimensions
        ]
        trainable = settings["rank"] * sum(
            input_size + output_size for input_size, output_size in selected
        ) * layers
        vocab = int(getattr(config, "vocab_size", 0) or 0)
        per_layer = (
            2 * hidden * hidden
            + 2 * hidden * kv_width
            + 3 * hidden * intermediate
            + 2 * hidden
        )
        total_estimate = layers * per_layer + vocab * hidden
        return jsonify(
            {
                "ok": True,
                "hidden_size": hidden,
                "layers": layers,
                "intermediate_size": intermediate,
                "trainable_estimate": trainable,
                "total_estimate": total_estimate,
                "percent_estimate": round(
                    100 * trainable / max(total_estimate, 1), 4
                ),
            }
        )
    except (ValueError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Could not estimate parameters")
        return jsonify({"ok": False, "error": f"Could not estimate parameters: {exc}"}), 500


@app.post("/api/train/start")
def start_training() -> Any:
    """Validate a training request and start one background training worker."""
    global _worker
    try:
        payload = request.get_json()
        settings = _settings_from_payload(payload)
        corpus_path = _corpus_path(payload.get("corpus_file"))
        pairs = read_tagged_file(corpus_path)
        tokenizer = _tokenizer_for(settings)
        _, dataset_stats = prepare_examples(
            pairs,
            tokenizer,
            settings["max_seq_len"],
            settings["mask_user_prompt"],
        )
        adapter_path = None
        if payload.get("resume_adapter"):
            adapter_name = _safe_run_name(payload.get("adapter_name"))
            adapter_candidate = (ADAPTERS_DIR / adapter_name).resolve()
            if not adapter_candidate.is_dir():
                raise ValueError(f"Adapter '{adapter_name}' was not found.")
            adapter_path = str(adapter_candidate)
            if not (
                (adapter_candidate / "adapter_config.json").is_file()
                or (adapter_candidate / "lorain_config.json").is_file()
            ):
                raise ValueError("Selected folder is not a recognized adapter.")
        run_name = _safe_run_name(payload.get("run_name") or "lorain-run")
        output_path = ADAPTERS_DIR / run_name
        if output_path.exists():
            raise ValueError(
                f"Adapter run folder '{run_name}' already exists; choose a new run name."
            )
        ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
        with _state_lock:
            if _worker is not None and _worker.is_alive():
                raise ValueError("A training or evaluation job is already running.")
            _stop_event.clear()
            _worker = threading.Thread(
                target=_run_training,
                args=(settings, run_name, adapter_path),
                daemon=True,
                name=f"lorain-{uuid.uuid4().hex[:8]}",
            )
            _worker.start()
        _log(f"Training job '{run_name}' queued.")
        return jsonify(
            {
                "ok": True,
                "run_name": run_name,
                "state": "starting",
                "dataset": dataset_stats,
            }
        ), 202
    except (ValueError, DatasetFormatError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Could not start training")
        return jsonify({"ok": False, "error": f"Could not start training: {exc}"}), 500


@app.post("/api/train/stop")
def stop_training() -> Any:
    """Request cooperative stop; the worker saves its adapter at a safe boundary."""
    with _state_lock:
        if (
            _worker is None
            or not _worker.is_alive()
            or _status.get("state") not in {"starting", "training"}
        ):
            return jsonify({"ok": False, "error": "No training job is running."}), 409
        _stop_event.set()
        _status["state"] = "stopping"
    _log("Stop requested; waiting for a safe optimizer boundary and adapter save.")
    _emit({"type": "status", **_status_copy()})
    return jsonify({"ok": True, "state": "stopping"})


def _engine_for_saved_adapter(
    payload: dict[str, Any], adapter_path: Path | None
) -> LoRAEngine:
    """Return an engine with ``adapter_path`` attached read-only (or any base if None).

    Must be called with ``_engine_lock`` held. Reuses the connected base model's
    settings when one is loaded; otherwise validates the model fields from the
    payload. A previously attached adapter is discarded by reloading a clean base,
    because PEFT injects LoRA layers into the base modules in place.
    """
    global _engine, _engine_key
    with _state_lock:
        if _worker is not None and _worker.is_alive():
            raise RuntimeError(
                "A training, evaluation, model connection, or export job is running; "
                "wait for it to finish before loading a saved adapter."
            )
    if _engine_key is not None:
        settings = {
            "model_path": _engine_key[0],
            "local_files_only": _engine_key[1],
            "device_mode": _engine_key[2],
            "precision": _engine_key[3],
        }
    else:
        settings = _model_settings_from_payload(payload)

    if adapter_path is None:
        # Frozen-base-only: any loaded engine works (its adapter is bypassed).
        return _engine if _engine is not None else _get_engine(settings)
    if _engine is not None and _engine.adapter_source == str(adapter_path):
        return _engine
    if _engine is not None and _engine.adapter_kind is not None:
        _log(f"Releasing adapter '{_engine.adapter_name}' to load '{adapter_path.name}'.")
        _engine.close()
        _engine = None
        _engine_key = None
        reclaim_cpp_ram()
    engine = _get_engine(settings)
    _log(f"Loading saved adapter from disk: {adapter_path}")
    try:
        engine.load_adapter_for_inference(adapter_path)
    except Exception:
        # Leave no half-wrapped model behind; the next request reloads a clean base.
        engine.close()
        _engine = None
        _engine_key = None
        reclaim_cpp_ram()
        raise
    with _state_lock:
        _status["loaded_adapter"] = adapter_path.name
    _log(f"Saved adapter '{adapter_path.name}' loaded for inference.")
    _emit({"type": "status", **_status_copy()})
    return engine


@app.post("/api/generate")
def generate() -> Any:
    """Run base/LoRA inference on the active adapter or a saved adapter from disk."""
    try:
        payload = request.get_json()
        mode = str(payload.get("mode") or ("compare" if payload.get("compare", True) else "lora"))
        if mode not in {"compare", "lora", "base"}:
            raise ValueError("Generation mode must be compare, lora, or base.")
        adapter_name = str(payload.get("adapter_name") or "").strip()
        adapter_path = _saved_adapter_path(adapter_name) if adapter_name else None
        try:
            with _engine_lock:
                if adapter_path is not None or (mode == "base" and _engine is None):
                    engine = _engine_for_saved_adapter(
                        payload, adapter_path if mode != "base" else None
                    )
                else:
                    engine = _engine
                    if engine is None or (mode != "base" and engine.adapter_kind is None):
                        raise RuntimeError(
                            "No adapter is active. Pick one from the Saved adapter "
                            "dropdown, or start/resume a LoRA training run."
                        )
                result = engine.generate(
                    prompt=str(payload.get("prompt", "")),
                    max_new_tokens=int(payload.get("max_new_tokens", 200)),
                    temperature=float(payload.get("temperature", 0.1)),
                    top_k=int(payload.get("top_k", 5)),
                    top_p=float(payload.get("top_p", 0.9)),
                    repetition_penalty=float(payload.get("repetition_penalty", 1.0)),
                    stop_sequences=payload.get("stop_sequences", ["</IDEAL_RESPONSE>"]),
                    compare=mode == "compare",
                    adapter_strength=float(payload.get("adapter_strength", 1.0)),
                    mode=mode,
                )
                result["adapter_name"] = (
                    engine.adapter_name if engine.adapter_kind and mode != "base" else None
                )
        finally:
            reclaim_cpp_ram()
        return jsonify({"ok": True, **result})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Generation failed")
        return jsonify({"ok": False, "error": f"Generation failed: {exc}"}), 500


@app.post("/api/merge")
def merge_adapter() -> Any:
    """Merge the active adapter into a new standalone model directory."""
    try:
        payload = request.get_json()
        run_name = _safe_run_name(payload.get("run_name") or "lorain-merged")
        strength = float(payload.get("adapter_strength", 1.0))
        if not 0.0 <= strength <= 1.5:
            raise ValueError("Merge strength must be between 0 and 1.5.")
        destination = MERGED_DIR / run_name
        with _engine_lock:
            if _engine is None or _engine.adapter_kind is None:
                raise RuntimeError("Load a trained adapter before merging.")
            saved_path = _engine.merge_adapter(destination, strength=strength)
        _log(
            f"Merged standalone model saved to {saved_path} "
            f"(strength={strength:.2f})."
        )
        return jsonify({"ok": True, "path": saved_path, "adapter_strength": strength})
    except (ValueError, RuntimeError, FileExistsError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Adapter merge failed")
        return jsonify({"ok": False, "error": f"Adapter merge failed: {exc}"}), 500


@app.post("/api/export/gguf")
def start_gguf_export() -> Any:
    """Queue named GGUF export variants from the active model and adapter."""
    global _worker
    reserved_targets: list[Path] = []
    try:
        payload = request.get_json()
        export_name = _safe_run_name(payload.get("export_name"))
        quantizations = _gguf_quantizations(payload.get("quantizations"))
        strength = float(payload.get("adapter_strength", 1.0))
        if not 0.0 <= strength <= 1.5:
            raise ValueError("Merge strength must be between 0 and 1.5.")
        converter, quantizer = _gguf_tools(
            payload.get("llama_cpp_path"), quantizations
        )

        with _engine_lock:
            if _engine is None or _engine.adapter_kind is None:
                raise RuntimeError(
                    "Connect a model and load or train a LoRA adapter before exporting."
                )

        GGUF_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        targets = [
            GGUF_EXPORTS_DIR / f"{export_name}-{quantization}.gguf"
            for quantization in quantizations
        ]
        for target in targets:
            descriptor = os.open(
                str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
            os.close(descriptor)
            reserved_targets.append(target)

        with _state_lock:
            if _worker is not None and _worker.is_alive():
                raise ValueError(
                    "A training, evaluation, model connection, or export job is already running."
                )
            _status.update(
                {
                    "export_state": "queued",
                    "export_progress": 0.0,
                    "export_message": f"Preparing {len(targets)} GGUF variant(s).",
                }
            )
            _worker = threading.Thread(
                target=_run_gguf_export,
                args=(
                    export_name,
                    quantizations,
                    strength,
                    converter,
                    quantizer,
                    targets,
                ),
                daemon=True,
                name=f"lorain-gguf-{uuid.uuid4().hex[:8]}",
            )
            _worker.start()
        _emit({"type": "status", **_status_copy()})
        return jsonify(
            {
                "ok": True,
                "export_name": export_name,
                "quantizations": quantizations,
                "state": "queued",
            }
        ), 202
    except (ValueError, RuntimeError, FileExistsError) as exc:
        for target in reserved_targets:
            target.unlink(missing_ok=True)
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        for target in reserved_targets:
            target.unlink(missing_ok=True)
        app.logger.exception("Could not start GGUF export")
        return jsonify({"ok": False, "error": f"Could not start GGUF export: {exc}"}), 500


@app.post("/api/evaluate/rubric")
def start_rubric_evaluation() -> Any:
    """Validate a saved adapter and rubric, then launch deterministic evaluation."""
    global _engine, _engine_key, _worker
    try:
        payload = request.get_json()
        model_settings = {
            "model_path": payload.get("model_path"),
            "local_files_only": payload.get("local_files_only", True),
        }
        model_path = _model_path(model_settings)
        local_files_only = bool(model_settings["local_files_only"])
        device_mode = str(payload.get("device_mode", "auto"))
        precision = str(payload.get("precision", "auto"))
        if device_mode not in {"auto", "cpu", "cuda"}:
            raise ValueError("Device mode must be Auto Detect, CPU, or CUDA.")
        if precision not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported precision selection.")
        if device_mode == "cpu" and precision != "float32":
            raise ValueError("CPU evaluation requires float32 precision.")
        if device_mode == "cuda" and precision == "float32":
            raise ValueError("CUDA evaluation requires bfloat16 or float16 precision.")
        max_new_tokens = int(payload.get("max_new_tokens", 160))
        if not 1 <= max_new_tokens <= 600:
            raise ValueError("Max new tokens must be between 1 and 600.")
        grading_mode = str(payload.get("grading_mode") or "strict").strip().lower()
        if grading_mode not in GRADING_MODES:
            raise ValueError("Grading mode must be 'strict' or 'lenient'.")

        adapter_name = _safe_run_name(payload.get("adapter_name"))
        adapter_path = (ADAPTERS_DIR / adapter_name).resolve()
        try:
            adapter_path.relative_to(ADAPTERS_DIR.resolve())
        except ValueError as exc:
            raise ValueError("Selected adapter must be inside adapters/.") from exc
        if not adapter_path.is_dir() or not (
            (adapter_path / "adapter_config.json").is_file()
            or (adapter_path / "lorain_config.json").is_file()
        ):
            raise ValueError(f"Saved adapter '{adapter_name}' was not found.")
        rubric_file = str(payload.get("rubric_file") or "").strip()
        rubric_path: Path | None = None
        if rubric_file:
            if (
                Path(rubric_file).name != rubric_file
                or Path(rubric_file).suffix.lower() != ".json"
            ):
                raise ValueError("Choose a JSON rubric from eval_rubrics/.")
            rubric_path = (EVAL_RUBRICS_DIR / rubric_file).resolve()
            try:
                rubric_path.relative_to(EVAL_RUBRICS_DIR.resolve())
            except ValueError as exc:
                raise ValueError("Custom rubric must be inside eval_rubrics/.") from exc
            if not rubric_path.is_file():
                raise ValueError(f"Custom rubric '{rubric_file}' was not found.")
        rubric_count = len(load_rubric(rubric_path))

        with _state_lock:
            if _worker is not None and _worker.is_alive():
                raise ValueError("A training or evaluation job is already running.")
        with _engine_lock:
            if _engine is not None:
                _engine.close()
                _engine = None
                _engine_key = None
        with _state_lock:
            _status.update(
                {
                    "model_connection": "evaluating",
                    "connected_model": "",
                    "requested_model": model_path,
                    "model_error": "",
                }
            )
        with _state_lock:
            if _worker is not None and _worker.is_alive():
                raise ValueError("A training or evaluation job is already running.")
            _eval_stop_event.clear()
            _status["evaluation_stopping"] = False
            _worker = threading.Thread(
                target=_run_rubric_evaluation,
                args=(
                    model_path,
                    str(adapter_path),
                    adapter_name,
                    str(rubric_path) if rubric_path else None,
                    local_files_only,
                    device_mode,
                    precision,
                    max_new_tokens,
                    grading_mode,
                ),
                daemon=True,
                name=f"lorain-eval-{uuid.uuid4().hex[:8]}",
            )
            _worker.start()
        _log(f"Rubric evaluation queued for adapter '{adapter_name}'.")
        return jsonify(
            {
                "ok": True,
                "state": "evaluating",
                "adapter_name": adapter_name,
                "rubric_count": rubric_count,
            }
        ), 202
    except (ValueError, RubricValidationError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Could not start rubric evaluation")
        return jsonify(
            {"ok": False, "error": f"Could not start rubric evaluation: {exc}"}
        ), 500


@app.post("/api/evaluate/stop")
def stop_rubric_evaluation() -> Any:
    """Request a cooperative halt; the worker stops after the current rubric prompt."""
    with _state_lock:
        if (
            _worker is None
            or not _worker.is_alive()
            or _status.get("state") != "evaluating"
        ):
            return jsonify({"ok": False, "error": "No rubric evaluation is running."}), 409
        _eval_stop_event.set()
        _status["evaluation_stopping"] = True
    _log("Rubric stop requested; finishing the current prompt, then saving partial results.")
    _emit({"type": "status", **_status_copy()})
    return jsonify({"ok": True, "state": "stopping"})


@app.get("/api/telemetry")
def telemetry() -> Any:
    """Return the latest training and system telemetry as JSON."""
    return jsonify({"status": _status_copy(), "system": _system_telemetry()})


@app.get("/api/events")
def events() -> Response:
    """Stream sequenced telemetry and activity events using server-sent events."""
    try:
        last_id = int(request.headers.get("Last-Event-ID", request.args.get("after", "0")))
    except ValueError:
        last_id = 0

    def generate_events() -> Any:
        """Yield new events and periodic keep-alive comments."""
        cursor = last_id
        while True:
            with _events_condition:
                pending = [event for event in _event_history if event["id"] > cursor]
                if not pending:
                    _events_condition.wait(timeout=12)
                    pending = [event for event in _event_history if event["id"] > cursor]
            if pending:
                for event in pending:
                    cursor = event["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(event)}\n\n"
            else:
                yield ": keep-alive\n\n"

    return Response(
        stream_with_context(generate_events()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    """Run the development server bound to localhost only."""
    app.run(host="127.0.0.1", port=int(os.environ.get("LORAIN_PORT", "5000")), threaded=True)
