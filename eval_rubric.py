"""Offline Base-versus-LoRA factual-accuracy rubric evaluator and CLI."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


DEFAULT_RUBRIC: list[dict[str, Any]] = [
    {
        "id": "v1_port_22",
        "category": "Ports & Protocols",
        "prompt": "What is TCP port 22 used for?",
        "required_all": ["ssh"],
        "required_any": ["encrypt", "remote", "shell", "command"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>", "telnet"],
    },
    {
        "id": "v1_port_445",
        "category": "Ports & Protocols",
        "prompt": "What service uses TCP port 445?",
        "required_all": ["smb"],
        "required_any": ["file", "windows", "sharing", "lateral"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v1_event_4624_4625",
        "category": "Windows Event IDs",
        "prompt": "What is the difference between Windows Event ID 4624 and 4625?",
        "required_all": ["4624", "4625"],
        "required_any": ["success", "fail", "logon", "brute"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v1_event_7045",
        "category": "Windows Event IDs",
        "prompt": "What does Windows Event ID 7045 indicate?",
        "required_all": ["service"],
        "required_any": ["install", "new", "persist", "system"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v1_http_401_403",
        "category": "HTTP & Exit Codes",
        "prompt": "What is the difference between HTTP 401 and HTTP 403?",
        "required_all": ["401", "403"],
        "required_any": ["credential", "auth", "permission", "forbid", "denied"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v1_exit_127",
        "category": "HTTP & Exit Codes",
        "prompt": "What does exit code 127 mean in Bash?",
        "required_all": ["not found"],
        "required_any": ["path", "command", "binary", "misspell"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v2_sha256",
        "category": "Security Concepts",
        "prompt": "Why cannot a SHA-256 hash be decrypted?",
        "required_all": ["one-way"],
        "required_any": ["irreversible", "digest", "encrypt", "brute"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v3_triage_404",
        "category": "Analyst Triage",
        "prompt": "What do repeated HTTP 404 responses from one IP suggest?",
        "required_all": [],
        "required_any": ["scan", "directory", "enum", "path", "automat"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v4_ss_tulpn",
        "category": "Linux Flags",
        "prompt": "What do the flags in ss -tulpn mean?",
        "required_all": ["tcp", "udp", "numeric"],
        "required_any": ["listen", "pid", "process", "socket"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v4_grep_rnii",
        "category": "Linux Flags",
        "prompt": "What do the flags in grep -rnIi mean?",
        "required_all": ["recursiv"],
        "required_any": ["line", "binary", "case", "ignore"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v4_dev_null",
        "category": "Linux Flags",
        "prompt": "What does 2>/dev/null do at the end of a Linux command?",
        "required_all": ["error"],
        "required_any": ["stderr", "null", "redirect", "hide", "suppress"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
    {
        "id": "v5_netstat_ano",
        "category": "Windows Flags",
        "prompt": "What do the flags in netstat -ano mean on Windows?",
        "required_all": ["pid"],
        "required_any": ["numeric", "connection", "port", "process", "all"],
        "forbidden": ["</IDEAL_RESPONSE>", "<USER_PROMPT>"],
    },
]

ProgressCallback = Callable[[int, int, str], None]

GRADING_MODES = ("strict", "lenient")
MAX_SYNONYMS_PER_KEY = 4

# Lenient-mode expansions for prose anchors only. Keys are matched against whole
# (case-insensitive) rubric terms; technical tokens are never expanded.
LENIENT_SYNONYMS: dict[str, list[str]] = {
    "long": ["full-format", "detailed", "extended", "verbose"],
    "root": ["superuser", "administrator", "uid 0", "admin"],
    "privileges": ["permissions", "rights", "authority", "access"],
    "registration": ["registrar", "ownership", "whois", "registry"],
    "numeric": ["numerical", "numbers", "no dns", "without dns"],
    "suppress": ["suppresses", "prevent", "omit", "disable"],
    "discard": ["discards", "drop", "ignore", "silence"],
    "one-way": ["irreversible", "non-reversible", "cannot be decrypted", "unidirectional"],
    "authentication": ["authenticate", "login", "logon", "credentials"],
    "forbidden": ["denied", "unauthorized", "permission denied", "blocked"],
    "directory": ["folder", "path", "dir", "subdirectory"],
    "create": ["creates", "make", "initialize", "new"],
    "change": ["changes", "switch", "move", "navigate"],
    "current": ["active", "present", "working", "local"],
    "display": ["displays", "show", "shows", "print"],
    "filter": ["filters", "isolate", "isolates", "select"],
    "recursive": ["recursively", "subdirectories", "directory tree", "nested"],
    "delimiter": ["separator", "field separator", "delimited", "split"],
    "offline": ["saved", "archived", "capture file", "pcap"],
    "encrypted": ["tls", "ssl", "ciphertext", "secured"],
    "cleartext": ["unencrypted", "plaintext", "plain text", "unsecured"],
    "listening": ["listen", "open", "waiting", "bound"],
    "process": ["pid", "program", "daemon", "executable"],
    "enumeration": ["scanning", "probing", "discovery", "reconnaissance"],
    "simulate": ["simulates", "preview", "previews", "dry run"],
}

# Terms that must always match verbatim: CLI flags (-t, --force), anything with a
# digit (ports, exit codes, UID 0, SHA-256), and shell-ish syntax (2>/dev/null).
_TECHNICAL_TERM = re.compile(r"^-|\d|[/<>|$=\\]")


def is_technical_term(term: str) -> bool:
    """Return True for flags, ports, numbers, and commands that stay exact."""
    return bool(_TECHNICAL_TERM.search(term.strip()))


def _synonym_present(synonym: str, normalized: str) -> bool:
    """Match a synonym on word boundaries so 'dir' does not hit 'redirect'."""
    pattern = rf"(?<![a-z0-9]){re.escape(synonym.lower())}(?![a-z0-9])"
    return re.search(pattern, normalized) is not None


def _term_match(term: str, normalized: str, grading_mode: str) -> str | None:
    """Return the text that satisfied ``term`` (itself or a synonym), else None."""
    lowered = term.lower()
    if lowered in normalized:
        return lowered
    if grading_mode != "lenient" or is_technical_term(term):
        return None
    for synonym in LENIENT_SYNONYMS.get(lowered, [])[:MAX_SYNONYMS_PER_KEY]:
        if _synonym_present(synonym, normalized):
            return synonym.lower()
    return None


@dataclass(frozen=True)
class ItemScore:
    """Store grading results for one prompt across Base and LoRA passes."""

    item_id: str
    category: str
    prompt: str
    base_output: str
    lora_output: str
    base_passed: bool
    lora_passed: bool
    base_notes: str
    lora_notes: str


class RubricValidationError(ValueError):
    """Report malformed custom evaluation rubrics with a useful message."""


def load_rubric(rubric_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load a custom JSON rubric or return a copy of the built-in test cases."""
    if rubric_path is None:
        raw_rubric = [dict(item) for item in DEFAULT_RUBRIC]
    else:
        path = Path(rubric_path)
        try:
            raw_rubric = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RubricValidationError(f"Could not read rubric '{path}': {exc}") from exc

    if not isinstance(raw_rubric, list) or not raw_rubric:
        raise RubricValidationError("A rubric must be a non-empty JSON list.")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, value in enumerate(raw_rubric, start=1):
        if not isinstance(value, dict):
            raise RubricValidationError(f"Rubric item {index} must be a JSON object.")
        item = dict(value)
        for field in ("id", "category", "prompt"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise RubricValidationError(
                    f"Rubric item {index} needs a non-empty '{field}' string."
                )
            item[field] = item[field].strip()
        if item["id"] in seen_ids:
            raise RubricValidationError(f"Duplicate rubric id: {item['id']}")
        seen_ids.add(item["id"])
        for field in (
            "required_all",
            "required_any",
            "forbidden",
            "required_regex_all",
            "required_regex_any",
            "forbidden_regex",
        ):
            terms = item.get(field, [])
            if not isinstance(terms, list) or any(
                not isinstance(term, str) or not term.strip() for term in terms
            ):
                raise RubricValidationError(
                    f"Rubric item '{item['id']}' field '{field}' must be a list "
                    "of non-empty strings."
                )
            item[field] = [term.strip() for term in terms]
        for pattern in (
            item["required_regex_all"]
            + item["required_regex_any"]
            + item["forbidden_regex"]
        ):
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise RubricValidationError(
                    f"Rubric item '{item['id']}' has an invalid regex '{pattern}': {exc}"
                ) from exc
        if not (
            item["required_all"]
            or item["required_any"]
            or item["required_regex_all"]
            or item["required_regex_any"]
        ):
            raise RubricValidationError(
                f"Rubric item '{item['id']}' needs at least one required anchor."
            )
        validated.append(item)
    return validated


def grade_response(
    response_text: str,
    required_all: list[str],
    required_any: list[str],
    forbidden: list[str],
    required_regex_all: list[str] | None = None,
    required_regex_any: list[str] | None = None,
    forbidden_regex: list[str] | None = None,
    grading_mode: str = "strict",
) -> tuple[bool, str]:
    """Check response length, required anchors, and forbidden strings.

    ``grading_mode="lenient"`` lets prose anchors in ``required_all`` and
    ``required_any`` match a capped synonym list; technical terms, regex patterns,
    and forbidden terms are always matched exactly.
    """
    if grading_mode not in GRADING_MODES:
        raise ValueError(f"grading_mode must be one of {GRADING_MODES}.")
    normalized = re.sub(r"\s+", " ", response_text).strip().lower()
    if len(normalized) < 12:
        return False, "FAIL: empty or too short (<12 characters)"

    for bad_term in forbidden:
        if bad_term.lower() in normalized:
            return False, f"FAIL: forbidden leak '{bad_term}'"
    for pattern in forbidden_regex or []:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return False, f"FAIL: forbidden pattern '{pattern}'"

    synonym_hits: list[str] = []

    def matched(term: str) -> bool:
        """Return whether ``term`` matches, recording any lenient synonym used."""
        hit = _term_match(term, normalized, grading_mode)
        if hit is not None and hit != term.lower():
            synonym_hits.append(f"{term}->{hit}")
        return hit is not None

    missing_all = [term for term in required_all if not matched(term)]
    missing_all.extend(
        pattern
        for pattern in required_regex_all or []
        if re.search(pattern, normalized, flags=re.IGNORECASE) is None
    )
    if missing_all:
        return False, f"FAIL: missing required anchors/patterns {missing_all}"

    any_terms = required_any or []
    any_patterns = required_regex_any or []
    if (any_terms or any_patterns) and not (
        any(matched(term) for term in any_terms)
        or any(
            re.search(pattern, normalized, flags=re.IGNORECASE)
            for pattern in any_patterns
        )
    ):
        return False, f"FAIL: no expected keyword or pattern matched {any_terms + any_patterns}"
    if synonym_hits:
        return True, f"PASS (lenient: {', '.join(synonym_hits)})"
    return True, "PASS"


def _pass_summary(scores: list[ItemScore], prefix: str) -> dict[str, Any]:
    """Summarize pass counts and per-category rubric accuracy."""
    total = len(scores)
    passed = sum(bool(getattr(score, f"{prefix}_passed")) for score in scores)
    categories: dict[str, dict[str, int | float]] = {}
    for score in scores:
        category = categories.setdefault(
            score.category, {"passed": 0, "total": 0, "pass_percent": 0.0}
        )
        category["total"] += 1
        if getattr(score, f"{prefix}_passed"):
            category["passed"] += 1
    for category in categories.values():
        category["pass_percent"] = round(
            100.0 * int(category["passed"]) / max(int(category["total"]), 1), 1
        )
    return {
        "passed": passed,
        "total": total,
        "pass_percent": round(100.0 * passed / max(total, 1), 1),
        "categories": categories,
    }


def evaluate_engine(
    engine: Any,
    rubric: list[dict[str, Any]],
    max_new_tokens: int = 160,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Any = None,
    grading_mode: str = "strict",
) -> dict[str, Any]:
    """Run deterministic Base-vs-LoRA generations and score the rubric items.

    ``cancel_event`` is an optional ``threading.Event``-like object checked between
    rubric items; once set, the run stops after the current prompt and the report
    covers only the completed items.
    """
    if not 1 <= max_new_tokens <= 600:
        raise ValueError("max_new_tokens must be between 1 and 600.")
    if grading_mode not in GRADING_MODES:
        raise ValueError(f"grading_mode must be one of {GRADING_MODES}.")
    if not rubric:
        raise RubricValidationError("Cannot evaluate an empty rubric.")

    scores: list[ItemScore] = []
    cancelled = False
    for index, item in enumerate(rubric, start=1):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        generated = engine.generate(
            prompt=item["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            stop_sequences=[],
            compare=True,
            adapter_strength=1.0,
        )
        base_output = str(generated.get("base") or "")
        lora_output = str(generated.get("lora") or "")
        base_passed, base_notes = grade_response(
            base_output,
            item["required_all"],
            item["required_any"],
            item["forbidden"],
            item.get("required_regex_all", []),
            item.get("required_regex_any", []),
            item.get("forbidden_regex", []),
            grading_mode=grading_mode,
        )
        lora_passed, lora_notes = grade_response(
            lora_output,
            item["required_all"],
            item["required_any"],
            item["forbidden"],
            item.get("required_regex_all", []),
            item.get("required_regex_any", []),
            item.get("forbidden_regex", []),
            grading_mode=grading_mode,
        )
        scores.append(
            ItemScore(
                item_id=item["id"],
                category=item["category"],
                prompt=item["prompt"],
                base_output=base_output,
                lora_output=lora_output,
                base_passed=base_passed,
                lora_passed=lora_passed,
                base_notes=base_notes,
                lora_notes=lora_notes,
            )
        )
        if progress_callback is not None:
            progress_callback(index, len(rubric), item["id"])

    serialized_scores = [asdict(score) for score in scores]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "grading_mode": grading_mode,
        "decoding": {
            "strategy": "greedy",
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "adapter_strength": 1.0,
        },
        "rubric_count": len(rubric),
        "completed_count": len(scores),
        "cancelled": cancelled,
        "base": _pass_summary(scores, "base"),
        "lora": _pass_summary(scores, "lora"),
        "items": serialized_scores,
        "failed_items": [
            item
            for item in serialized_scores
            if not item["lora_passed"]
        ],
    }


def _adapter_settings(adapter_dir: Path) -> dict[str, Any]:
    """Read adapter architecture settings from PEFT or fallback metadata."""
    fallback_config = adapter_dir / "lorain_config.json"
    peft_config = adapter_dir / "adapter_config.json"
    config_path = fallback_config if fallback_config.is_file() else peft_config
    if not config_path.is_file():
        raise FileNotFoundError(
            f"No PEFT or LoRain adapter configuration found in '{adapter_dir}'."
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read adapter config '{config_path}': {exc}") from exc

    target_modules = config.get("target_modules", [])
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    if isinstance(target_modules, dict):
        target_modules = list(target_modules.keys())
    if not isinstance(target_modules, list) or not target_modules:
        raise ValueError(f"Adapter config '{config_path}' has no target_modules.")
    rank = config.get("rank", config.get("r"))
    alpha = config.get("alpha", config.get("lora_alpha"))
    dropout = config.get("dropout", config.get("lora_dropout", 0.0))
    if isinstance(rank, dict):
        rank = next(iter(rank.values()), None)
    if isinstance(alpha, dict):
        alpha = next(iter(alpha.values()), None)
    if rank is None or alpha is None:
        raise ValueError(f"Adapter config '{config_path}' is missing rank or alpha.")
    return {
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "target_modules": [str(module) for module in target_modules],
    }


def load_adapter_engine(
    base_model_dir: str | Path,
    adapter_dir: str | Path,
    offline_only: bool = True,
    device_mode: str = "auto",
    precision: str = "auto",
) -> Any:
    """Load the selected base and saved PEFT/fallback adapter into LoRAEngine."""
    try:
        from lora_engine import LoRAEngine
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Transformers are required. Install requirements.txt."
        ) from exc

    base_path = Path(base_model_dir).expanduser()
    adapter_path = Path(adapter_dir).expanduser()
    if base_path.exists() and not base_path.is_dir():
        raise ValueError(f"Base model path is not a folder: {base_path}")
    if offline_only and not base_path.is_dir():
        raise FileNotFoundError(f"Base model folder not found: {base_path}")
    if not adapter_path.exists() or not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter folder not found: {adapter_path}")

    adapter_settings = _adapter_settings(adapter_path)
    engine = LoRAEngine(
        str(base_path),
        local_files_only=offline_only,
        device_mode=device_mode,
        precision=precision,
    )
    try:
        engine.configure_adapter(**adapter_settings, adapter_path=str(adapter_path))
    except Exception:
        engine.close()
        raise
    return engine


def run_evaluation(
    base_model_dir: str | Path,
    adapter_dir: str | Path,
    rubric_path: str | Path | None = None,
    max_new_tokens: int = 160,
    offline_only: bool = True,
    output_dir: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
    device_mode: str = "auto",
    precision: str = "auto",
    cancel_event: Any = None,
    grading_mode: str = "strict",
) -> dict[str, Any]:
    """Load a local adapter, evaluate it, and save a timestamped JSON report."""
    if grading_mode not in GRADING_MODES:
        raise ValueError(f"grading_mode must be one of {GRADING_MODES}.")
    rubric = load_rubric(rubric_path)
    engine = load_adapter_engine(
        base_model_dir,
        adapter_dir,
        offline_only=offline_only,
        device_mode=device_mode,
        precision=precision,
    )
    try:
        report = evaluate_engine(
            engine,
            rubric,
            max_new_tokens=max_new_tokens,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            grading_mode=grading_mode,
        )
        reports_path = Path(output_dir) if output_dir else Path(__file__).parent / "eval_reports"
        reports_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if report.get("cancelled"):
            timestamp += "-partial"
        suffix = 1
        report["base_model"] = str(base_model_dir)
        report["adapter"] = str(adapter_dir)
        report["rubric_source"] = str(rubric_path) if rubric_path else "built-in"
        report["rubric"] = rubric
        report["settings"] = {
            "offline_only": offline_only,
            "device_mode": device_mode,
            "precision": precision,
            "max_new_tokens": max_new_tokens,
            "grading_mode": grading_mode,
        }
        while True:
            suffix_part = f"-{suffix}" if suffix > 1 else ""
            report_path = reports_path / f"rubric-{timestamp}{suffix_part}.json"
            report["report_path"] = str(report_path)
            try:
                with report_path.open("x", encoding="utf-8") as report_file:
                    json.dump(report, report_file, indent=2)
                break
            except FileExistsError:
                suffix += 1
        return report
    finally:
        engine.close()
        try:
            from lora_engine import reclaim_cpp_ram

            reclaim_cpp_ram()
        except ImportError:
            pass


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run an offline evaluation, and print its summary."""
    parser = argparse.ArgumentParser(
        description="Evaluate a local LoRA adapter against a factual-accuracy rubric."
    )
    parser.add_argument("--base-model-dir", required=True, type=Path)
    parser.add_argument("--adapter-dir", required=True, type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--grading-mode", choices=list(GRADING_MODES), default="strict")
    parser.add_argument("--device-mode", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--precision",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
    )
    parser.add_argument(
        "--allow-online",
        action="store_false",
        dest="offline_only",
        help="Permit Transformers to resolve model files online.",
    )
    parser.set_defaults(offline_only=True)
    args = parser.parse_args(argv)
    report = run_evaluation(
        base_model_dir=args.base_model_dir,
        adapter_dir=args.adapter_dir,
        rubric_path=args.rubric,
        max_new_tokens=args.max_new_tokens,
        offline_only=args.offline_only,
        device_mode=args.device_mode,
        precision=args.precision,
        grading_mode=args.grading_mode,
    )
    print(
        f"Base: {report['base']['passed']}/{report['base']['total']} "
        f"({report['base']['pass_percent']:.1f}%) | "
        f"LoRA: {report['lora']['passed']}/{report['lora']['total']} "
        f"({report['lora']['pass_percent']:.1f}%)"
    )
    print(f"JSON report: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
