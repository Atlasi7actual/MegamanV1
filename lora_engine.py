"""Local model loading, LoRA adaptation, training, probing, and inference."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Generator

# Cap OpenMP/MKL pools at the 4 physical cores before torch loads (respects user overrides).
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
import torch.nn as nn

from dataset_parser import PreparedExample, prepare_examples


TelemetryCallback = Callable[[dict[str, Any]], None]


def reclaim_cpp_ram() -> None:
    """Run Python GC, then ask the Windows CRT heap to return freed pages to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("ucrtbase")._heapmin()
    except Exception:
        pass


class LoRALinear(nn.Module):
    """A frozen linear layer with a trainable low-rank A/B update."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        """Create a LoRA wrapper whose parameters match the base layer device/dtype."""
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be greater than zero.")
        if alpha < 0:
            raise ValueError("LoRA alpha cannot be negative.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA dropout must be in the range [0, 1).")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                base_layer.in_features,
                device=base_layer.weight.device,
                dtype=base_layer.weight.dtype,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                rank,
                device=base_layer.weight.device,
                dtype=base_layer.weight.dtype,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = float(alpha) / rank
        self.scale_multiplier = 1.0
        self.adapter_enabled = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the frozen projection plus its enabled low-rank update."""
        base_output = self.base_layer(inputs)
        if not self.adapter_enabled:
            return base_output
        adapter_inputs = self.dropout(inputs)
        update = adapter_inputs @ self.lora_A.transpose(0, 1)
        update = update @ self.lora_B.transpose(0, 1)
        return base_output + update * self.scaling * self.scale_multiplier

    def merge_into_base(self, strength: float | None = None) -> None:
        """Fold the current low-rank update into the frozen base weight."""
        effective_strength = (
            self.scale_multiplier if strength is None else float(strength)
        )
        with torch.no_grad():
            merged = self.lora_B @ self.lora_A
            self.base_layer.weight.add_(
                merged.to(self.base_layer.weight.dtype),
                alpha=self.scaling * effective_strength,
            )


class ActivationProbe:
    """Capture recent activation magnitudes and adapter gradient norms."""

    def __init__(self) -> None:
        """Initialize an empty probe and removable hook registry."""
        self.activations: dict[str, float] = {}
        self._last_gradient_norms: dict[str, float] = {}
        self._handles: list[Any] = []

    def attach(self, model: nn.Module) -> None:
        """Attach forward hooks to transformer blocks and LoRA projections."""
        self.detach()
        for name, module in model.named_modules():
            is_transformer_block = bool(
                re.search(r"\.layers\.\d+$", name)
                or re.search(r"\.h\.\d+$", name)
                or re.search(r"\.blocks\.\d+$", name)
            )
            is_peft_lora_layer = hasattr(module, "lora_A") and hasattr(module, "lora_B")
            if isinstance(module, LoRALinear) or is_transformer_block or is_peft_lora_layer:
                self._handles.append(
                    module.register_forward_hook(self._make_hook(name or "model"))
                )

    def _make_hook(self, name: str) -> Callable[..., None]:
        """Create a hook that stores a finite scalar output norm."""
        def capture(*hook_args: Any) -> None:
            """Record the RMS magnitude of a tensor-like module output."""
            output = hook_args[2]
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, torch.Tensor) and tensor.numel():
                value = tensor.detach().float().norm().item()
                self.activations[name] = value if math.isfinite(value) else 0.0

        return capture

    def gradient_norms(self, model: nn.Module) -> dict[str, float]:
        """Return gradient L2 norms for trainable LoRA A/B matrices."""
        result: dict[str, float] = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and ("lora_A" in name or "lora_B" in name or ".lora_" in name):
                if parameter.grad is not None:
                    result[name] = float(parameter.grad.detach().float().norm().item())
        if result:
            self._last_gradient_norms = result
        return dict(self._last_gradient_norms)

    def detach(self) -> None:
        """Remove hooks created by this probe."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class LoRAEngine:
    """Own a local causal language model and its active LoRA adapter."""

    def __init__(
        self,
        model_path: str,
        local_files_only: bool = True,
        device_mode: str = "auto",
        precision: str = "auto",
    ) -> None:
        """Load a tokenizer and base model from the specified local/HF path."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required. Install the packages in requirements.txt."
            ) from exc

        self.model_path = model_path
        self.local_files_only = local_files_only
        self.device, self.dtype = self._resolve_device(device_mode, precision)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=local_files_only, use_fast=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=local_files_only,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.probe = ActivationProbe()
        self.probe.attach(self.model)
        self.adapter_kind: str | None = None
        self.adapter_name: str | None = None
        self.target_modules: list[str] = []
        self.rank = 0
        self.alpha = 0.0
        self.dropout = 0.0
        self._peft_module: Any = None
        # Resolved folder of an adapter loaded read-only from disk for inference.
        self.adapter_source: str | None = None

    @staticmethod
    def _resolve_device(device_mode: str, precision: str) -> tuple[torch.device, torch.dtype]:
        """Choose a supported device and precision, failing on incompatible requests."""
        if device_mode == "cpu" or precision == "float32":
            return torch.device("cpu"), torch.float32
        if device_mode == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but no CUDA device is available.")
            if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("This CUDA device does not support bfloat16.")
            return (
                torch.device("cuda"),
                torch.bfloat16 if precision == "bfloat16" else torch.float16,
            )
        if torch.cuda.is_available():
            use_bfloat16 = precision == "bfloat16" or (
                precision == "auto" and torch.cuda.is_bf16_supported()
            )
            return (
                torch.device("cuda"),
                torch.bfloat16 if use_bfloat16 else torch.float16,
            )
        return torch.device("cpu"), torch.float32

    def configure_adapter(
        self,
        rank: int,
        alpha: float,
        dropout: float,
        target_modules: list[str],
        adapter_path: str | None = None,
    ) -> None:
        """Attach a PEFT adapter or the built-in PyTorch fallback to the base model."""
        if rank <= 0 or not target_modules:
            raise ValueError("A positive rank and at least one target module are required.")
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.target_modules = list(target_modules)

        try:
            from peft import LoraConfig, PeftModel, get_peft_model

            self._peft_module = (LoraConfig, PeftModel, get_peft_model)
        except ImportError:
            self._peft_module = None

        fallback_resume = bool(
            adapter_path and (Path(adapter_path) / "lorain_config.json").is_file()
        )
        if adapter_path and not fallback_resume:
            if self._peft_module is None:
                raise RuntimeError(
                    "Resuming a PEFT adapter requires peft; the fallback format "
                    "is loaded through its own saved configuration."
                )
            _, peft_model, _ = self._peft_module
            self.model = peft_model.from_pretrained(
                self.model, adapter_path, is_trainable=True
            )
            self.adapter_kind = "peft"
            self.adapter_name = Path(adapter_path).name
        elif not fallback_resume and self._peft_module is not None:
            lora_config, _, get_peft_model = self._peft_module
            config = lora_config(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, config)
            self.adapter_kind = "peft"
            self.adapter_name = "default"
        else:
            self._install_fallback(rank, alpha, dropout, target_modules)
            self.adapter_kind = "torch"
            self.adapter_name = "default"

        if fallback_resume and adapter_path is not None:
            self._load_fallback_adapter(Path(adapter_path))
        self.model.to(self.device)
        self.model.train()
        self.probe.attach(self.model)

    def load_adapter_for_inference(self, adapter_path: str | Path) -> None:
        """Attach a saved adapter read-only for generation, without any training state.

        PEFT folders are loaded with ``PeftModel.from_pretrained(is_trainable=False)``;
        LoRain fallback folders are rebuilt from their ``lorain_config.json``. Both run
        inside ``torch.inference_mode()`` so no autograd state is allocated.
        """
        if self.adapter_kind is not None:
            raise RuntimeError(
                "An adapter is already attached; load saved adapters on a fresh base model."
            )
        path = Path(adapter_path).resolve()
        fallback_config = path / "lorain_config.json"
        peft_config = path / "adapter_config.json"
        with torch.inference_mode():
            if fallback_config.is_file():
                metadata = json.loads(fallback_config.read_text(encoding="utf-8"))
                self.configure_adapter(
                    rank=int(metadata["rank"]),
                    alpha=float(metadata["alpha"]),
                    dropout=float(metadata.get("dropout", 0.0)),
                    target_modules=[str(name) for name in metadata["target_modules"]],
                    adapter_path=str(path),
                )
                for parameter in self.model.parameters():
                    parameter.requires_grad_(False)
            elif peft_config.is_file():
                try:
                    from peft import PeftModel
                except ImportError as exc:
                    raise RuntimeError(
                        "Loading a saved PEFT adapter requires the peft package."
                    ) from exc
                config = json.loads(peft_config.read_text(encoding="utf-8"))
                self.model = PeftModel.from_pretrained(
                    self.model, str(path), is_trainable=False
                )
                self.adapter_kind = "peft"
                self.adapter_name = path.name
                self.rank = int(config.get("r") or 0)
                self.alpha = float(config.get("lora_alpha") or 0.0)
                self.dropout = float(config.get("lora_dropout") or 0.0)
                targets = config.get("target_modules") or []
                self.target_modules = (
                    [targets] if isinstance(targets, str) else [str(t) for t in targets]
                )
                self.model.to(self.device)
            else:
                raise RuntimeError(f"'{path}' is not a recognized adapter folder.")
        self.adapter_name = path.name
        self.adapter_source = str(path)
        self.model.eval()
        self.probe.attach(self.model)
        reclaim_cpp_ram()

    def _install_fallback(
        self, rank: int, alpha: float, dropout: float, target_modules: list[str]
    ) -> None:
        """Replace matching linear modules with the native PyTorch LoRA wrapper."""
        replacements = 0
        for parent in [module for _, module in self.model.named_modules()]:
            for child_name, child in list(parent.named_children()):
                if child_name not in target_modules or not isinstance(child, nn.Linear):
                    continue
                wrapper = LoRALinear(child, rank, alpha, dropout)
                setattr(parent, child_name, wrapper)
                replacements += 1
        if not replacements:
            raise RuntimeError(
                "No matching nn.Linear modules were found for target modules: "
                + ", ".join(target_modules)
            )

    def _load_fallback_adapter(self, adapter_path: Path) -> None:
        """Load fallback adapter weights and metadata from a saved run directory."""
        metadata_path = adapter_path / "lorain_config.json"
        weights_path = adapter_path / "adapter_model.bin"
        if not metadata_path.is_file() or not weights_path.is_file():
            raise RuntimeError(f"'{adapter_path}' is not a LoRain fallback adapter.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("target_modules") != self.target_modules
            or metadata.get("rank") != self.rank
            or float(metadata.get("alpha", -1)) != self.alpha
            or float(metadata.get("dropout", -1)) != self.dropout
        ):
            raise RuntimeError(
                "Resume rank, alpha, dropout, or target modules do not match the "
                "saved fallback adapter architecture."
            )
        # weights_only=True refuses pickled code objects. There is deliberately no
        # fallback to a full unpickle: torch>=2.2 (requirements.txt) supports it.
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if unexpected or any("lora_" in key for key in missing):
            raise RuntimeError(
                "Saved adapter weights do not match this model's module layout."
            )

    def parameter_counts(self) -> dict[str, int | float]:
        """Report trainable and total parameter counts for the active model."""
        total = sum(parameter.numel() for parameter in self.model.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        return {
            "trainable": trainable,
            "total": total,
            "percent": round(100.0 * trainable / max(total, 1), 4),
        }

    def model_nodes(self) -> list[dict[str, Any]]:
        """Describe transformer layers and LoRA matrices for the visualizer."""
        nodes: list[dict[str, Any]] = []
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                gradients = self.probe.gradient_norms(self.model)
                nodes.append(
                    {
                        "name": name,
                        "kind": "lora",
                        "a_shape": list(module.lora_A.shape),
                        "b_shape": list(module.lora_B.shape),
                        "trainable": module.lora_A.numel() + module.lora_B.numel(),
                        "gradient_norm": math.sqrt(
                            gradients.get(f"{name}.lora_A", 0.0) ** 2
                            + gradients.get(f"{name}.lora_B", 0.0) ** 2
                        ),
                        "activation_norm": self.probe.activations.get(name, 0.0),
                    }
                )
            elif hasattr(module, "lora_A") and hasattr(module, "lora_B"):
                adapter_a = getattr(module, "lora_A", {})
                adapter_b = getattr(module, "lora_B", {})
                if not hasattr(adapter_a, "items") or not hasattr(adapter_b, "items"):
                    continue
                for adapter_key, a_layer in adapter_a.items():
                    b_layer = adapter_b[adapter_key] if adapter_key in adapter_b else None
                    if b_layer is None or not hasattr(a_layer, "weight") or not hasattr(b_layer, "weight"):
                        continue
                    a_name = f"{name}.lora_A.{adapter_key}.weight"
                    b_name = f"{name}.lora_B.{adapter_key}.weight"
                    gradients = self.probe.gradient_norms(self.model)
                    nodes.append(
                        {
                            "name": name,
                            "kind": "lora",
                            "a_shape": [
                                int(a_layer.weight.shape[0]),
                                int(a_layer.weight.shape[1]),
                            ],
                            "b_shape": [
                                int(b_layer.weight.shape[0]),
                                int(b_layer.weight.shape[1]),
                            ],
                            "trainable": a_layer.weight.numel() + b_layer.weight.numel(),
                            "gradient_norm": math.sqrt(
                                gradients.get(a_name, 0.0) ** 2
                                + gradients.get(b_name, 0.0) ** 2
                            ),
                            "activation_norm": self.probe.activations.get(name, 0.0),
                        }
                    )
        if not nodes:
            for name, module in self.model.named_modules():
                if "lora_A" in name and hasattr(module, "weight"):
                    nodes.append(
                        {
                            "name": name,
                            "kind": "lora",
                            "a_shape": list(module.weight.shape),
                            "b_shape": [],
                            "trainable": module.weight.numel(),
                            "gradient_norm": 0.0,
                            "activation_norm": self.probe.activations.get(name, 0.0),
                        }
                    )
        return nodes

    def save_adapter(self, output_dir: str | Path) -> str:
        """Save the active adapter without serializing the frozen base model."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=False)
        if self.adapter_kind == "peft":
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
        else:
            state = {
                key: value.detach().cpu()
                for key, value in self.model.state_dict().items()
                if "lora_A" in key or "lora_B" in key
            }
            torch.save(state, path / "adapter_model.bin")
            (path / "lorain_config.json").write_text(
                json.dumps(
                    {
                        "base_model": self.model_path,
                        "rank": self.rank,
                        "alpha": self.alpha,
                        "dropout": self.dropout,
                        "target_modules": self.target_modules,
                        "format": "lorain-torch-v1",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.tokenizer.save_pretrained(path)
        reclaim_cpp_ram()
        return str(path)

    def merge_adapter(
        self, output_dir: str | Path, strength: float = 1.0
    ) -> str:
        """Merge the active adapter into a standalone model directory."""
        if not 0.0 <= float(strength) <= 1.5:
            raise ValueError("Merge strength must be between 0 and 1.5.")
        path = Path(output_dir)
        if path.exists():
            raise FileExistsError(f"Merge destination already exists: {path}")
        if self.adapter_kind == "peft":
            with self._adapter_state(True, float(strength)):
                merged = self.model.merge_and_unload()
            self.model = merged
        else:
            _merge_fallback_layers(self.model, strength=float(strength))
            merged = self.model
        merged.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        self.adapter_kind = None
        return str(path)

    def _chat_prompt(self, prompt: str) -> str:
        """Create the user-only inference prompt using the native chat template."""
        if getattr(self.tokenizer, "chat_template", None):
            return str(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return f"User: {prompt}\nAssistant:"

    @contextlib.contextmanager
    def _adapter_state(self, enabled: bool, strength: float) -> Generator[None, None, None]:
        """Temporarily enable/disable adapters and apply a relative strength."""
        fallback_modules = [
            module for module in self.model.modules() if isinstance(module, LoRALinear)
        ]
        previous = [
            (module.adapter_enabled, module.scale_multiplier)
            for module in fallback_modules
        ]
        for module in fallback_modules:
            module.adapter_enabled = enabled
            module.scale_multiplier = strength

        peft_context = None
        peft_scaling: list[tuple[nn.Module, dict[str, float]]] = []
        if self.adapter_kind == "peft" and not enabled:
            disable = getattr(self.model, "disable_adapter", None)
            if disable is not None:
                peft_context = disable()
                peft_context.__enter__()
        elif self.adapter_kind == "peft" and enabled:
            for module in self.model.modules():
                scaling = getattr(module, "scaling", None)
                if isinstance(scaling, dict):
                    peft_scaling.append((module, dict(scaling)))
                    for adapter_key in list(scaling):
                        scaling[adapter_key] *= strength
        try:
            yield
        finally:
            if peft_context is not None:
                peft_context.__exit__(None, None, None)
            for module, original_scaling in peft_scaling:
                setattr(module, "scaling", original_scaling)
            for module, (was_enabled, old_strength) in zip(fallback_modules, previous):
                module.adapter_enabled = was_enabled
                module.scale_multiplier = old_strength

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.1,
        top_k: int = 5,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        stop_sequences: list[str] | None = None,
        compare: bool = True,
        adapter_strength: float = 1.0,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Generate a base/adapter comparison, adapter-only, or base-only response.

        ``mode`` is one of ``"compare"``, ``"lora"``, or ``"base"``; when omitted it
        is derived from ``compare`` for backward compatibility. An adapter strength
        of 0.0 bypasses the LoRA weights entirely via ``disable_adapter()`` instead
        of computing a zero-scaled update.
        """
        if mode is None:
            mode = "compare" if compare else "lora"
        if mode not in {"compare", "lora", "base"}:
            raise ValueError("Generation mode must be compare, lora, or base.")
        if mode != "base" and self.adapter_kind is None:
            raise RuntimeError("No LoRA adapter is attached; choose Frozen Base Only.")
        if not prompt.strip():
            raise ValueError("Enter a prompt before generating.")
        if not 1 <= max_new_tokens <= 600:
            raise ValueError("max_new_tokens must be between 1 and 600.")
        if temperature < 0 or top_k < 0 or not 0.1 <= top_p <= 1.0:
            raise ValueError("Invalid temperature, top-k, or top-p value.")
        if not 1.0 <= repetition_penalty <= 1.5:
            raise ValueError("Repetition penalty must be between 1.0 and 1.5.")
        if not 0.0 <= adapter_strength <= 1.5:
            raise ValueError("Adapter strength must be between 0 and 1.5.")

        encoded = self.tokenizer(
            self._chat_prompt(prompt), return_tensors="pt"
        ).to(self.device)
        do_sample = temperature > 0
        generation_args: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_args.update(
                {
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                }
            )

        def generate_one(enabled: bool, strength: float) -> str:
            """Run generation in one adapter state and return only new text."""
            with self._adapter_state(enabled, strength), torch.inference_mode():
                output = self.model.generate(**encoded, **generation_args)
            new_tokens = output[0, encoded["input_ids"].shape[1] :]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            return _trim_stop_sequences(text, stop_sequences or [])

        bypass = adapter_strength <= 0.0
        was_training = self.model.training
        self.model.eval()
        try:
            base_text: str | None = None
            lora_text: str | None = None
            if mode in {"compare", "lora"}:
                lora_text = generate_one(not bypass, adapter_strength)
            if mode == "base":
                base_text = generate_one(False, 0.0)
            elif mode == "compare":
                # A bypassed LoRA pass already is the frozen base; skip the duplicate pass.
                base_text = lora_text if bypass else generate_one(False, 0.0)
            return {
                "lora": lora_text,
                "base": base_text,
                "mode": mode,
                "adapter_strength": adapter_strength,
                "lora_bypassed": bypass and mode != "base",
            }
        finally:
            self.model.train(was_training)

    def _snapshot_adapter_state(self) -> dict[str, torch.Tensor]:
        """Clone trainable LoRA weights to CPU for best-checkpoint retention."""
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
            or "lora_A" in name
            or "lora_B" in name
            or ".lora_" in name
        }

    def _restore_adapter_state(self, snapshot: dict[str, torch.Tensor]) -> None:
        """Restore a previously captured LoRA parameter snapshot in place."""
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if name in snapshot:
                    parameter.copy_(
                        snapshot[name].to(device=parameter.device, dtype=parameter.dtype)
                    )

    @staticmethod
    def _compute_lr(
        base_lr: float,
        step_index: int,
        planned_steps: int,
        warmup_steps: int,
        lr_schedule: str,
        min_lr_ratio: float,
    ) -> float:
        """Compute step learning rate with linear warmup and optional decay."""
        if warmup_steps > 0 and step_index < warmup_steps:
            return base_lr * min((step_index + 1) / warmup_steps, 1.0)
        if lr_schedule == "constant":
            return base_lr
        decay_steps = max(planned_steps - warmup_steps, 1)
        progress = min(max((step_index - warmup_steps) / decay_steps, 0.0), 1.0)
        if lr_schedule == "linear":
            return base_lr * (1.0 - (1.0 - min_lr_ratio) * progress)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor)

    @staticmethod
    def _summarize_gradients(gradients: dict[str, float]) -> dict[str, float]:
        """Aggregate LoRA A/B L2 norms and peak layer gradient magnitude."""
        a_sq = 0.0
        b_sq = 0.0
        peak = 0.0
        for name, value in gradients.items():
            sq = value * value
            if "lora_A" in name:
                a_sq += sq
            elif "lora_B" in name:
                b_sq += sq
            if value > peak:
                peak = value
        return {
            "total": math.sqrt(a_sq + b_sq),
            "lora_a": math.sqrt(a_sq),
            "lora_b": math.sqrt(b_sq),
            "max": peak,
        }

    @staticmethod
    def _count_zero_grad_modules(model: nn.Module) -> tuple[int, int]:
        """Count targeted LoRA projections that received no gradient this step.

        Parameters are grouped by the module path before ``.lora_`` (for example
        ``...self_attn.q_proj``), which covers both PEFT names
        (``q_proj.lora_A.default.weight``) and fallback names (``q_proj.lora_A``).
        A module counts as zero-gradient only when *every* LoRA parameter in it
        has a ``None`` or all-zero gradient. Checking per module rather than per
        parameter avoids a false alarm on the first step, where ``lora_A`` always
        gets zero gradient because ``lora_B`` is zero-initialized.

        Must be called after ``backward()`` and before ``optimizer.zero_grad()``.
        Returns ``(zero_gradient_modules, total_lora_modules)``.
        """
        has_gradient: dict[str, bool] = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad or ".lora_" not in name:
                continue
            module_name = name.split(".lora_", 1)[0]
            grad = parameter.grad
            nonzero = bool(grad is not None and grad.detach().abs().sum().item() > 0.0)
            has_gradient[module_name] = has_gradient.get(module_name, False) or nonzero
        zero_count = sum(1 for flowing in has_gradient.values() if not flowing)
        return zero_count, len(has_gradient)

    @staticmethod
    def _diagnostic_fields(diag: dict[str, Any]) -> dict[str, Any]:
        """Project running diagnostics into the flat telemetry field names.

        These keys are emitted on every ``metrics`` event and on the final
        ``validation`` event. Because app.py merges events into its status
        snapshot, they also appear in ``/api/telemetry`` polling and SSE
        ``status`` events, and the final values go into ``training_run.json``.

        * ``best_val_ppl`` / ``best_val_step``: lowest validation perplexity
          (``exp(val_loss)``) seen so far and the optimizer step it came from.
        * ``overfit_delta``: ``val_loss - train_loss`` from the most recent
          validation pass. Positive means validation is worse than training.
          Between passes it holds its last value.
        * ``clip_rate`` / ``clipped_steps`` / ``clip_steps_total``: running share
          of optimizer steps whose pre-clip grad norm exceeded ``max_grad_norm``.
          ``clip_rate`` is ``None`` when clipping is disabled (``max_grad_norm == 0``).
        * ``zero_grad_modules`` / ``lora_module_count``: LoRA projections with
          no gradient on the current step, out of all LoRA projections.
        * ``val_token_acc``: exact next-token (argmax) match percentage over
          supervised validation tokens from the latest validation pass.
        """
        clip_total = int(diag["clip_steps_total"])
        best_loss = diag["best_val_loss"]
        return {
            "best_val_ppl": None if best_loss is None else math.exp(min(best_loss, 20.0)),
            "best_val_step": diag["best_val_step"],
            "overfit_delta": diag["overfit_delta"],
            "clip_rate": (
                100.0 * int(diag["clipped_steps"]) / clip_total if clip_total else None
            ),
            "clipped_steps": int(diag["clipped_steps"]),
            "clip_steps_total": clip_total,
            "zero_grad_modules": diag["zero_grad_modules"],
            "lora_module_count": diag["lora_module_count"],
            "val_token_acc": diag["val_token_acc"],
        }

    def train(
        self,
        examples: list[PreparedExample],
        settings: dict[str, Any],
        emit: TelemetryCallback,
        stop_event: Any,
    ) -> dict[str, Any]:
        """Train adapter weights with optional validation and cooperative stopping.

        ``emit`` receives one ``{"type": "metrics", ...}`` dict per optimizer step
        and a final ``{"type": "validation", ...}`` dict when a validation split
        exists. Both include the diagnostic readout fields documented in
        :meth:`_diagnostic_fields`. The returned summary includes the final
        diagnostics under ``"diagnostics"``.

        Best-validation tracking for the readout always runs. The weight
        snapshot/restore only runs when ``save_best_checkpoint`` is enabled. When
        it is enabled, ``best_val_step`` is the step whose weights get restored.
        """
        if not examples:
            raise ValueError("The tokenized dataset contains no examples.")
        epochs = int(settings["epochs"])
        batch_size = int(settings["batch_size"])
        accumulation = int(settings["gradient_accumulation_steps"])
        validate_fraction = float(settings["validation_fraction"])
        seed = int(settings.get("seed", 42))
        lr_schedule = str(settings.get("lr_schedule", "cosine"))
        min_lr_ratio = float(settings.get("min_lr_ratio", 0.1))
        max_grad_norm = float(settings.get("max_grad_norm", 1.0))
        save_best = bool(settings.get("save_best_checkpoint", True))

        if validate_fraction and len(examples) > 1:
            shuffled = list(examples)
            random.Random(seed).shuffle(shuffled)
            validation_count = max(1, int(len(shuffled) * validate_fraction))
            validation = shuffled[:validation_count]
            training = shuffled[validation_count:] or shuffled
        else:
            training, validation = list(examples), []
        trainable_params = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(settings["learning_rate"]),
            weight_decay=float(settings["weight_decay"]),
        )
        batches_per_epoch = math.ceil(len(training) / batch_size)
        steps_per_epoch = math.ceil(batches_per_epoch / accumulation)
        planned_steps = max(steps_per_epoch * epochs, 1)
        max_steps = int(settings["max_steps"])
        if max_steps > 0:
            planned_steps = min(planned_steps, max_steps)

        global_step = 0
        processed_tokens = 0
        started = time.monotonic()
        last_loss = 0.0
        group_loss_total = 0.0
        group_loss_batches = 0
        stopped = False
        best_val_loss: float | None = None
        best_step = 0
        best_snapshot: dict[str, torch.Tensor] | None = None
        # Running state for the "Diagnostic Readouts" strip; see _diagnostic_fields.
        diag: dict[str, Any] = {
            "best_val_loss": None,
            "best_val_step": None,
            "overfit_delta": None,
            "clipped_steps": 0,
            "clip_steps_total": 0,
            "zero_grad_modules": None,
            "lora_module_count": None,
            "val_token_acc": None,
        }

        def record_validation(val_loss: float, token_acc: float | None, step: int) -> None:
            """Fold one validation pass into the readout state."""
            if diag["best_val_loss"] is None or val_loss < diag["best_val_loss"]:
                diag["best_val_loss"] = val_loss
                diag["best_val_step"] = step
            diag["overfit_delta"] = val_loss - last_loss
            diag["val_token_acc"] = token_acc

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(epochs):
            if stop_event.is_set():
                stopped = True
                break
            self.model.train()
            indices = list(range(len(training)))
            random.Random(seed + epoch).shuffle(indices)
            batch_groups = [
                indices[offset : offset + batch_size]
                for offset in range(0, len(indices), batch_size)
            ]
            for batch_index, batch_indices in enumerate(batch_groups):
                if stop_event.is_set():
                    stopped = True
                    break
                batch = _collate([training[index] for index in batch_indices], self)
                loss = self.model(**batch).loss
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("Training produced a non-finite loss.")
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, len(batch_groups) - group_start)
                (loss / group_size).backward()
                group_loss_total += float(loss.detach().item())
                group_loss_batches += 1
                should_step = (
                    (batch_index + 1) % accumulation == 0
                    or batch_index + 1 == len(batch_groups)
                )
                if not should_step:
                    continue

                if max_grad_norm > 0.0:
                    raw_norm_tensor = torch.nn.utils.clip_grad_norm_(
                        trainable_params, max_norm=max_grad_norm
                    )
                    raw_grad_norm = float(raw_norm_tensor.detach().float().item())
                    if not math.isfinite(raw_grad_norm):
                        raw_grad_norm = 0.0
                else:
                    raw_grad_norm = None

                warmup = int(settings["warmup_steps"])
                base_lr = float(settings["learning_rate"])
                current_lr = self._compute_lr(
                    base_lr,
                    global_step,
                    planned_steps,
                    warmup,
                    lr_schedule,
                    min_lr_ratio,
                )
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                gradients = self.probe.gradient_norms(self.model)
                grad_summary = self._summarize_gradients(gradients)
                if raw_grad_norm is None:
                    raw_grad_norm = grad_summary["total"]
                grad_clipped = bool(
                    max_grad_norm > 0.0 and raw_grad_norm > max_grad_norm
                )
                if max_grad_norm > 0.0:
                    diag["clip_steps_total"] += 1
                    diag["clipped_steps"] += int(grad_clipped)
                # Read gradients before zero_grad(set_to_none=True) wipes them.
                (
                    diag["zero_grad_modules"],
                    diag["lora_module_count"],
                ) = self._count_zero_grad_modules(self.model)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                last_loss = group_loss_total / max(group_loss_batches, 1)
                group_loss_total = 0.0
                group_loss_batches = 0

                validation_loss = None
                eval_every = int(settings["evaluate_every_steps"])
                if validation and eval_every > 0 and global_step % eval_every == 0:
                    validation_loss, token_acc = self._validation_pass(
                        validation, batch_size
                    )
                    record_validation(validation_loss, token_acc, global_step)
                    if save_best and (
                        best_val_loss is None or validation_loss < best_val_loss
                    ):
                        best_val_loss = validation_loss
                        best_step = global_step
                        best_snapshot = self._snapshot_adapter_state()
                    reclaim_cpp_ram()
                elapsed = max(time.monotonic() - started, 1e-6)
                token_count = sum(len(training[index].input_ids) for index in batch_indices)
                processed_tokens += token_count
                progress = min(global_step / planned_steps, 1.0)
                emit(
                    {
                        "type": "metrics",
                        "step": global_step,
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "progress": progress,
                        "train_loss": last_loss,
                        "validation_loss": validation_loss,
                        "perplexity": math.exp(min(last_loss, 20.0)),
                        "learning_rate": current_lr,
                        "tokens_per_sec": processed_tokens / elapsed,
                        "eta_seconds": max(planned_steps - global_step, 0)
                        * elapsed
                        / max(global_step, 1),
                        "item_ids": [
                            training[index].item_id
                            for group in batch_groups[group_start : batch_index + 1]
                            for index in group
                        ],
                        "activations": dict(self.probe.activations),
                        "gradients": gradients,
                        "grad_norm_raw": raw_grad_norm,
                        "grad_norm_total": grad_summary["total"],
                        "grad_norm_a": grad_summary["lora_a"],
                        "grad_norm_b": grad_summary["lora_b"],
                        "grad_norm_max": grad_summary["max"],
                        "grad_clipped": grad_clipped,
                        "nodes": self.model_nodes(),
                        **self._diagnostic_fields(diag),
                    }
                )
                if max_steps > 0 and global_step >= max_steps:
                    break
            if stopped or (max_steps > 0 and global_step >= max_steps):
                break

        if validation:
            final_validation_loss, final_token_acc = self._validation_pass(
                validation, batch_size
            )
            record_validation(final_validation_loss, final_token_acc, global_step)
            if save_best and (
                best_val_loss is None or final_validation_loss < best_val_loss
            ):
                best_val_loss = final_validation_loss
                best_step = global_step
                best_snapshot = self._snapshot_adapter_state()
            reclaim_cpp_ram()
        else:
            final_validation_loss = None

        if final_validation_loss is not None:
            emit(
                {
                    "type": "validation",
                    "step": global_step,
                    "validation_loss": final_validation_loss,
                    **self._diagnostic_fields(diag),
                }
            )

        restored_best = False
        if (
            save_best
            and best_snapshot is not None
            and best_step > 0
            and best_step != global_step
        ):
            self._restore_adapter_state(best_snapshot)
            restored_best = True

        return {
            "steps": global_step,
            "stopped": stopped or stop_event.is_set(),
            "train_loss": last_loss,
            "validation_loss": final_validation_loss,
            "best_val_loss": best_val_loss,
            "best_step": best_step,
            "restored_best": restored_best,
            "parameter_counts": self.parameter_counts(),
            "diagnostics": self._diagnostic_fields(diag),
        }

    def _evaluate(self, examples: list[PreparedExample], batch_size: int) -> float:
        """Compute token-weighted mean loss for the validation split.

        Kept as a loss-only wrapper around :meth:`_validation_pass` so existing
        callers and tests keep their ``float`` return type.
        """
        return self._validation_pass(examples, batch_size)[0]

    def _validation_pass(
        self, examples: list[PreparedExample], batch_size: int
    ) -> tuple[float, float | None]:
        """Run one no-grad validation pass and return ``(loss, token_accuracy)``.

        Loss is the token-weighted mean of each batch's loss. Token accuracy is
        the percentage of supervised positions where the argmax prediction equals
        the next label. It uses the same causal shift as the HF loss: logits at
        ``t`` predict label ``t + 1``, ignoring ``-100``. With "Mask user prompt"
        on, the supervised positions are exactly the response tokens. With it off,
        prompt tokens are counted too. Accuracy is ``None`` when the model output
        has no ``logits`` tensor.
        """
        self.model.eval()
        weighted_loss = 0.0
        token_count = 0
        correct_tokens = 0
        scored_tokens = 0
        with torch.inference_mode():
            for offset in range(0, len(examples), batch_size):
                batch = _collate(examples[offset : offset + batch_size], self)
                output = self.model(**batch)
                if output.loss is not None:
                    batch_tokens = int(batch["labels"].ne(-100).sum().item())
                    if batch_tokens:
                        weighted_loss += float(output.loss.item()) * batch_tokens
                        token_count += batch_tokens
                logits = getattr(output, "logits", None)
                if isinstance(logits, torch.Tensor) and logits.dim() == 3:
                    targets = batch["labels"][:, 1:]
                    supervised = targets.ne(-100)
                    predictions = logits[:, :-1, :].argmax(dim=-1)
                    correct_tokens += int(
                        (predictions.eq(targets) & supervised).sum().item()
                    )
                    scored_tokens += int(supervised.sum().item())
        self.model.train()
        if not token_count:
            raise RuntimeError("Validation produced no response tokens.")
        accuracy = 100.0 * correct_tokens / scored_tokens if scored_tokens else None
        return weighted_loss / token_count, accuracy

    def prepare_dataset(
        self, corpus_path: str, max_seq_len: int, mask_user_prompt: bool
    ) -> tuple[list[PreparedExample], dict[str, Any]]:
        """Parse and tokenize a tagged corpus using this engine's tokenizer."""
        from dataset_parser import read_tagged_file

        pairs = read_tagged_file(corpus_path)
        return prepare_examples(pairs, self.tokenizer, max_seq_len, mask_user_prompt)

    def close(self) -> None:
        """Remove registered hooks and release the owned model references."""
        self.probe.detach()


def _collate(examples: list[PreparedExample], engine: LoRAEngine) -> dict[str, torch.Tensor]:
    """Pad examples into a batch and preserve ignored prompt labels."""
    pad_id = engine.tokenizer.pad_token_id
    width = max(len(example.input_ids) for example in examples)
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    attention_rows: list[list[int]] = []
    for example in examples:
        padding = width - len(example.input_ids)
        input_rows.append(example.input_ids + [pad_id] * padding)
        label_rows.append(example.labels + [-100] * padding)
        attention_rows.append([1] * len(example.input_ids) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long, device=engine.device),
        "labels": torch.tensor(label_rows, dtype=torch.long, device=engine.device),
        "attention_mask": torch.tensor(
            attention_rows, dtype=torch.long, device=engine.device
        ),
    }


def _merge_fallback_layers(model: nn.Module, strength: float = 1.0) -> None:
    """Fold fallback deltas and replace wrappers with ordinary linear layers."""
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.merge_into_base(strength=strength)
                setattr(parent, child_name, child.base_layer)


def _trim_stop_sequences(text: str, stop_sequences: list[str]) -> str:
    """Trim generated text at the earliest configured non-empty stop sequence."""
    stop_positions = [
        text.find(sequence)
        for sequence in stop_sequences
        if sequence and sequence in text
    ]
    return text[: min(stop_positions)] if stop_positions else text
