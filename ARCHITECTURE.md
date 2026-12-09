# LoRain Workbench Architecture

## Runtime shape

`app.py` owns the Flask routes, input validation, run state, bounded event history, and one daemon background worker for training, evaluation, connection, or export. `lora_engine.py` owns model/tokenizer lifecycle, adapter construction, hooks, the training loop, checkpoint operations, and generation. `dataset_parser.py` owns the tagged corpus grammar, chat-template formatting, token masking, truncation, and preflight statistics. The single HTML page is rendered from `templates/index.html`; `static/app.js` handles the local API, SSE, charts, canvas topology, and controls; `static/app.css` defines the dark command-center layout.

The app's paths are relative to its own folder, not the current shell directory:

| Path | Purpose |
|---|---|
| `models/` | Locally downloaded base models |
| `data/` | Tagged `.txt`/`.data` corpora |
| `adapters/<run_name>/` | PEFT or native fallback adapter-only checkpoints, plus `training_run.json` |
| `merged_models/<name>/` | Full standalone merged model |
| `gguf_exports/<name>-<quantization>.gguf` | Named llama.cpp-converted model variants |
| `eval_rubrics/*.json` | Optional custom held-out keyword/regex rubrics |
| `eval_reports/` | Timestamped JSON Base-vs-LoRA rubric evaluation reports |
| `tests/` | `unittest` suite; runs without any downloaded model |
| `*.py` in the root, other than the four modules | Standalone corpus tools (see *Corpus tools*); never imported by the app |

Model and dataset contents are not downloaded by this project. With Offline Lock on, tokenizer, config, and model loads use Transformers' `local_files_only=True`. The app binds to `127.0.0.1`; changing the host binding is intentionally not exposed as a UI option.

## Module details

### `dataset_parser.py`

- `DatasetPair` stores one prompt/response.
- `PreparedExample` stores truncated `input_ids`, labels, and source text.
- `DatasetFormatError` communicates actionable input and tokenization failures.
- `parse_tagged_text` accepts repeated `<USER_PROMPT>...</USER_PROMPT>` then `<IDEAL_RESPONSE>...</IDEAL_RESPONSE>` pairs and rejects missing, mismatched, or empty blocks.
- `read_tagged_file` reads UTF-8/UTF-8 BOM data and normalizes filesystem/encoding failures.
- `format_conversation` uses the tokenizer's native chat template when present and a plain `User:` / `Assistant:` layout otherwise.
- `prepare_examples` gets the full token sequence and the user-only generation prefix, truncates to `max_seq_len`, optionally masks the prompt prefix with `-100`, and returns counts, truncation warnings, and up to three exact formatted previews.

Length statistics use the original formatted input lengths, before truncation, so users can see what crossed the configured limit. The actual training tensors are clipped to that limit. Prompt masking uses the tokenizer's chat-template generation prefix (or the fallback `Assistant:` boundary); if truncation leaves no response target, validation fails explicitly.

### `lora_engine.py`

#### Adapter equation

For base linear output `W x + b`, the fallback computes:

```text
y = W x + b + s * B * A * Dropout(x)
s = alpha / r
A shape = [r, in_features]
B shape = [out_features, r]
```

`W` and `b` are frozen. `A` uses Kaiming-uniform initialization and `B` starts at zero, making the initial adapter update zero. The active inference strength multiplies `s`. PEFT creates the corresponding target-module adapters when available.

#### Engine components

- `LoRALinear` is the fallback trainable wrapper and implements merge as `W <- W + s * B A`.
- `ActivationProbe` installs forward hooks on transformer blocks and adapter layers. It stores finite output norms and caches A/B gradient norms before each optimizer update/gradient clear so live inspection retains the most recent gradient value.
- `LoRAEngine` loads `AutoTokenizer` and `AutoModelForCausalLM`, selects CPU/CUDA dtype, adds a PEFT or fallback adapter, counts parameters, serializes adapter-only state, merges a full model, and runs generation.
- The trainer splits a deterministic validation portion when enabled, shuffles training examples by epoch, pads batches, uses label `-100` for ignored positions, applies AdamW, clips gradients, optionally warms the learning rate, emits periodic validation metrics, and checks the stop event at safe loop boundaries.
- **Keep best validation checkpoint** (`save_best_checkpoint`) snapshots LoRA weights to CPU whenever validation loss reaches a new minimum. If that best step is not the final step, the weights are restored before saving.
- **Diagnostic readouts.** Every `metrics` event, and the final `validation` event, carries these fields (defined in `LoRAEngine._diagnostic_fields`):
  - `best_val_ppl`, `best_val_step`: lowest `exp(val_loss)` so far and its step. This is always tracked, even when checkpoint retention is off.
  - `overfit_delta`: `val_loss − train_loss` at the latest validation step. Train loss comes from a dropout-active forward pass, which biases the delta slightly negative.
  - `clip_rate`, `clipped_steps`, `clip_steps_total`: running share of optimizer steps whose pre-clip norm exceeded `max_grad_norm`. `clip_rate` is `null` when clipping is disabled.
  - `zero_grad_modules`, `lora_module_count`: LoRA projections in which *every* LoRA parameter had a `None` or all-zero gradient on the current step. Counting per module means the first step, where `lora_A` has zero gradient because `lora_B` starts at zero, is not reported as a dead module.
  - `val_token_acc`: argmax next-token accuracy on supervised validation positions (`logits[t]` vs `labels[t+1]`, skipping `-100`). These are response tokens only when prompt masking is on.

  Because app.py merges every event into its status snapshot, the same fields reach SSE, `/api/telemetry` polling, and the UI strip.
- Generation uses the same user prompt and decoding settings for adapter and base passes. PEFT uses its adapter-disable context for the base pass; fallback layers temporarily disable their delta. Stop strings are trimmed from decoded text.

Fallback checkpoints have `lorain_config.json` and `adapter_model.bin`. PEFT checkpoints use PEFT's `save_pretrained` layout. Both include tokenizer assets. Every run trained by the workbench also writes `training_run.json` (`format: lorain-run-v1`). It holds the run name, base model, corpus, settings, result summary, and final `diagnostics`. That file is informational only. Never put run metadata in `lorain_config.json`, because the presence of that file is how the code tells the fallback format apart from PEFT. Adapters saved before this change have no `training_run.json`. Merge uses a new output directory and refuses to replace one that already exists. It consumes the active in-memory adapter (PEFT unloads it; the fallback folds the delta and unwraps each wrapper back to its original `nn.Linear`), so the workbench requires a reload/resume before further adapter inference.

### `eval_rubric.py` and evaluation strategy

The built-in **Rubric Evaluation** tab is the fast, fully local check for domain-specific factual anchors. A deterministic greedy pass (`do_sample=False`, equivalent to temperature 0) runs each prompt through both the frozen base model and selected adapter. Each response passes only if it is at least 12 characters, contains every `required_all` anchor and `required_regex_all` pattern, contains at least one `required_any` anchor or `required_regex_any` pattern when supplied, and contains none of the forbidden strings or `forbidden_regex` patterns. Regexes use case-insensitive search against whitespace-normalized text. The tab reports separate Base and LoRA pass rates, categories, failed prompts, and both outputs. A report with the rubric, settings, per-item notes, and outputs is written to `eval_reports/`.

The built-in 12-item starter rubric samples ports/protocols, Windows Event IDs, HTTP/exit codes, security concepts, analyst triage, Linux flags, and Windows flags. It is a smoke-test rubric, **not** a substitute for a held-out, representative 25–50+ question set. Keep evaluation questions and anchors separate from training examples to avoid leakage. Keyword pass rates measure rubric-anchor coverage only; they do not prove an answer is complete, safe, or semantically correct. Review failures and use broader held-out tests before relying on an adapter.

Other useful evaluation methods, documented as optional extensions rather than required runtime dependencies:

1. **`lm-evaluation-harness` (`lm-eval`)**: run standard benchmarks before and after adapting, using matching model/tokenizer prompts and settings. Compare general capability as well as the target domain; benchmark differences are not automatically causal evidence of forgetting.
2. **ROUGE-L and BERTScore**: ROUGE-L measures token/phrase sequence overlap, while BERTScore estimates semantic similarity using a separately selected scorer model. They compare to a reference answer and complement, rather than replace, factual rubrics.
3. **Local LLM-as-a-judge**: a larger local model can rate factuality/tone against a reference, but judge prompts, model/version, rubric, and raw judgments should be retained. Judge scores are subjective and should be spot-checked by a human.

The rubric script is also a CLI, accepts a JSON rubric override, and defaults to offline loading. Optional external metrics and benchmark frameworks are not installed or invoked automatically.

### `app.py`

The module validates controls before model work, restricts corpus selection to `data/`, restricts run/merge/export names to safe path components, refuses output collisions, and keeps model access serialized with a reentrant lock. A background worker publishes status, metrics, and log events. **Stop** sets a `threading.Event`; it does not terminate a process or interrupt an optimizer operation. GGUF export snapshots and temporarily merges the active adapter, invokes the locally configured llama.cpp tools, then reloads the snapshot so the user can continue generating or training.

Every request first passes `_guard_local_requests` (a Flask `before_request` hook); see *Security model*.

The event stream uses a bounded in-memory history and monotonically increasing IDs. SSE clients can reconnect with `Last-Event-ID` (or `?after=`) and receive a heartbeat comment during idle periods. A separate JSON telemetry route supports polling. System RAM uses optional `psutil`; CUDA memory is reported when available.

## HTTP endpoints

All API routes return JSON except the SSE stream. POST bodies must be sent with `Content-Type: application/json`; anything else gets 415 before the route runs.

| Method / path | Request | Response and behavior |
|---|---|---|
| `GET /` | — | Serves the one-page workbench |
| `GET /api/bootstrap` | — | Scanned local model folders, adapters, corpora, custom rubrics, status snapshot, system telemetry |
| `POST /api/scan` | `{}` | Refreshes `models/`, `adapters/`, `data/`, and `eval_rubrics/` choices |
| `GET /api/adapters` | — | `{ok, adapters, active_adapter, active_adapter_source}`; lightweight adapter rescan that never waits on the model lock |
| `POST /api/model/connect` | Model path, offline mode, device, precision | Validates settings and asynchronously loads the selected model; connection status is published through telemetry |
| `POST /api/estimate` | Model and LoRA controls | Config-based approximate trainable/total counts; exact counts replace estimate when a model adapter is configured |
| `POST /api/validate` | Model, corpus, sequence length, mask controls | `{ok, stats, trainable_examples, formatted_preview}` or a 4xx/5xx `{ok:false,error}` |
| `POST /api/train/start` | Model, adapter, corpus, optimizer, compute settings | Validates/tokenizes first; returns 202 with run name and dataset stats, then starts the worker |
| `POST /api/train/stop` | `{}` | Requests cooperative stop and adapter save; returns 409 if no worker is active |
| `GET /api/events` | Optional `Last-Event-ID` | `text/event-stream` status/log/metric events; `metrics` and final `validation` events include the diagnostic readout fields |
| `GET /api/telemetry` | — | Current status (including the latest diagnostic readout fields) and RAM/VRAM snapshot |
| `POST /api/generate` | Prompt, compare mode, strength, decoding controls | `{ok, base, lora}` or explicit error |
| `POST /api/merge` | `{run_name}` | Merges active adapter to `merged_models/<run_name>/`; rejects existing destinations |
| `POST /api/export/gguf` | Export name, selected quantizations, llama.cpp path, merge strength | Queues conversion of the active model/adapter into named GGUF files under `gguf_exports/`; telemetry reports progress |
| `POST /api/evaluate/rubric` | Base model, saved adapter name, optional `eval_rubrics/` JSON filename, offline/device options, max new tokens, `grading_mode` (`strict` default or `lenient`) | Validates the local adapter/rubric and starts a background deterministic Base-vs-LoRA rubric evaluation; the report records `grading_mode` |
| `POST /api/evaluate/stop` | `{}` | Requests a cooperative stop after the current rubric prompt; a partial report is saved. Returns 409 if no evaluation is running |

Training settings have server-side range validation. Corpus files cannot escape `data/`; run and merge names are limited to letters, numbers, `.`, `_`, and `-`, and must begin with a letter/number. Custom base model paths are intentionally user-selectable local paths; model loading remains offline unless the user disables the lock.

Custom rubric JSON is a non-empty list of objects. Each item needs unique `id`, `category`, and `prompt` strings, plus at least one non-empty `required_all`, `required_any`, `required_regex_all`, or `required_regex_any` list entry. `forbidden`, `forbidden_regex`, and other required-anchor lists are optional; all list entries must be non-empty strings, and regex patterns are validated before the model worker starts.

## UI controls and interactions

### Left control rail

- Base-model dropdown lists only discovered local model folders containing `config.json`. The adjacent field accepts a different local folder or, with Offline Lock unchecked, a Hugging Face model identifier. No suggested model presets are inserted.
- **Connect Model** prompts for confirmation, then asynchronously loads the selected model. The UI displays the loaded model path, device, precision, and connection time separately from the Flask/API connection state.
- Scanning does not load or download models. The app asks before connecting a newly discovered single model; if multiple models appear, select one and use **Connect Model**. Auto-scan checks folders every 30 seconds by default and can be disabled; the most recent scan time is visible. **Scan Now** refreshes immediately.
- Offline Lock defaults checked. Scan re-reads local model, adapter, corpus, and rubric folders.
- Adapter run name selects a new `adapters/<run_name>/` location. Existing run names are rejected. Resume / Stack enables the saved-adapter dropdown.
- Rank offers 2/4/8/16/32; alpha is numeric; dropout ranges 0–0.5 by 0.05. q/k/v/o projections default selected; gate/up/down are optional. The parameter badge updates with dial values and switches to actual counts when known.
- Corpus, epochs, max steps (zero means epoch-limited), batch size, accumulation, max sequence length, validation fraction, evaluation cadence, learning rate, weight decay, warmup, device/precision, and prompt masking configure the run.
- Validate Dataset, Start Training, Stop & Save Adapter, Merge Adapter, and GGUF Export invoke the matching backend actions. GGUF Export supports Q4_K_M, Q5_K_M, Q8_0, and F16 in one batch; it uses the local llama.cpp converter and quantizer, keeps the active adapter available after export, and refuses to overwrite an existing named output.

### Center and right views

- The Adapter Network canvas renders a starfield-style connectome with curved sphere guides, dense paths between representative transformer-layer neuron clusters, and LoRA A/B bypass arcs. It supports pointer drag, wheel/button zoom, pulse toggling, and node inspection. Relative layer activation norms modulate node glow; adapter nodes show matrix shapes, trainable counts, and most recent gradient norm when telemetry is available.
- The dataset panel shows pair count, original min/average/max token lengths, truncations, warnings, and a formatted preview.
- The loss panel charts training and validation points separately and reports step/epoch, `exp(loss)` perplexity (capped for display safety), tokens/sec, ETA, RAM, VRAM, and activity.
- The **Gradient Stream** charts total, LoRA A, LoRA B, and pre-clip gradient norms per optimizer step, with a clip-status pill and a per-layer norm list.
- The **Diagnostic Readouts** row sits directly below the Gradient Stream. It has four cards in the existing `metric-grid` style:
  - Best Val PPL `@ step`
  - Overfit Delta (signed, 2 dp)
  - Clipped Rate `% (clipped/total)` with a 0-Grad Modules count that turns amber when non-zero
  - Val Token Acc

  The cards read the fields described under *Engine components*. They show `—` until data exists, and Clipped Rate shows `off` when `max_grad_norm` is 0.
- Training loss points are means of the microbatch losses contributing to each optimizer step. Validation loss is a mean of per-batch losses, weighted by each batch's count of labels other than `-100`. That count includes position 0, which the model never predicts. It equals the true number of next-token targets when position 0 is masked, which is always true with prompt masking on. With masking off, each example is over-counted by one label, a negligible bias for normal sequence lengths. Validation loss is emitted at the final validation as well as configured evaluation steps. The loss chart uses optimizer step on x, a padded dynamic loss range on y, and displays latest loss/perplexity values with step labels.
- The generator uses the active adapter. Compare mode invokes base and adapter on the same input; LoRA Only omits the base pass. Controls include adapter strength (0–1.5), 1–600 new tokens, temperature, top-k, top-p, repetition penalty, and comma-separated stop strings.
- The Evaluation tab selects a saved adapter and runs either the built-in factual-anchor rubric or a custom JSON rubric from `eval_rubrics/` with greedy decoding. Its pass/fail table and saved JSON report are independent of the training validation loss.
- The neural connectome remains the primary full-workspace view and resizes with the browser viewport. A compact bottom dock opens utility panels for controls, dataset validation, telemetry, and inference. Each panel can remain an in-page popout or detach through **Open Window** into a separate resizable browser window. Detached panels render the same application page in a panel-only mode, so controls and local API behavior continue working without separate panel-specific front-end logic. The browser controls the separate window's placement and may block it unless popups are allowed. The panel close control closes the detached window; the main workbench remains open. In-page popouts close with their close button, Escape, or an outside click. Opening an in-page popout does not move focus; keyboard activation enters its controls.

## Security model

The workbench is a single-user local tool with no authentication. It binds to `127.0.0.1`, which keeps other machines out. The remaining threat is a web page in the user's own browser sending requests to localhost. `_guard_local_requests` in `app.py` blocks that:

| Check | Applies to | Blocks | Response |
|---|---|---|---|
| Host header hostname ∈ {`127.0.0.1`, `localhost`, `::1`} | All requests | DNS rebinding, where an attacker's domain resolves to 127.0.0.1 and becomes same-origin | 403 |
| `Origin`, if present, equals this server's `host:port` exactly | POST etc. | Cross-site and `null`-origin form/fetch posts, and other localhost ports | 403 |
| `Sec-Fetch-Site` not `cross-site` / `same-site` | POST etc. | Cross-site requests in browsers that send fetch metadata | 403 |
| `Content-Type` is JSON | POST etc. | CORS "simple requests" (`text/plain`, forms) that skip preflight. Cross-site JSON needs a preflight, which the app never approves. | 415 |

Requests with no `Origin` header (curl, scripts, the test client) pass the Origin check by design. They cannot come from a web page, because browsers always attach `Origin` to cross-origin POSTs.

**Paths.** Corpus, rubric, adapter, run, merge, and export names are confined to their folders and a safe-name pattern. The model folder and the llama.cpp folder are user-chosen absolute paths, but `_reject_network_path` refuses UNC paths (`\\host\share`, `//host/share`). The llama.cpp converter is *executed*, so it must never come from another machine. Mapped drive letters are allowed, because only the local user can create them.

**Code execution from files on disk is trusted.** Transformers/PEFT load local model and adapter folders as given. Fallback adapters load with `torch.load(weights_only=True)`, which refuses pickled code; there is no fallback to a full unpickle. `subprocess` runs llama.cpp with an argument list and no shell. The UI writes all server- and model-produced text with `textContent`, never `innerHTML`.

**Out of scope.** Other OS accounts on the same machine can reach the port. A process already running as the user can do anything the workbench can.

## Corpus tools

Four standalone scripts in the project root prepare corpora by hand. The app never imports them. Their module docstrings carry the full option lists and caveats.

- `copilot_corpus_correct.py`: normalizes spacing to one blank line between pairs, in place, preserving any BOM.
- `scrub_corpus.py`: extracts pairs from a raw file, deduplicates prompts (case- and whitespace-insensitive), and optionally replaces every IPv4 literal with `<TARGET_IP>`. It writes a new file.
- `fix_and_clean_corpus.py`: a one-off repair of shell-expanded `$1`/`$?` text in PowerShell answers. It **overwrites** `data/input.txt` from `data/raw_backup.txt`.
- `make_imperative_corpus.py`: rewrites question prompts as instructions, splits combined-flag answers, adds phrasing variants, and can rewrite a rubric's prompts to match. It understands only the older `| Flag: … | Effect: …` answer shape.

## Operational limitations

- The workbench is a single-process local tool, not a multi-user job scheduler. It runs one training worker at a time.
- Training and generation share the model lock, so inference waits until training releases the model.
- Optimizer settings intentionally remain small and transparent; the UI does not claim distributed training or quantized loading.
- The connectome is a representative visualization, not a neuron-by-neuron rendering of the full model. Hook values are scalar norms, not stored activations.
- Native fallback wrapping matches target names against direct `nn.Linear` child names; architectures with fused/nonstandard projections may require a compatible target list or PEFT.
