# LoRain Workbench

*Self-taught language model tuning, for a portfolio.*

LoRain Workbench is a localhost-only Flask app for fine-tuning small causal language models with LoRA. In one browser page you can:

- validate a tagged instruction corpus,
- train a LoRA adapter on a local Hugging Face model and watch loss, gradients, and diagnostics live,
- compare base and adapted generations side by side,
- score both models on a keyword/regex rubric,
- merge the adapter or export it to GGUF for llama.cpp.

Everything runs on your machine. Nothing is downloaded unless you turn off **Offline lock**.

## Requirements

- Python 3.10 or newer
- PyTorch 2.2 or newer (`requirements.txt` installs it). CUDA is optional; CPU training works but is slow.
- A Hugging Face causal LM folder. Tested with `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0) and `meta-llama/Llama-3.2-1B-Instruct` (Llama 3.2 Community License; gated, so accept the license on Hugging Face first).

## Install and run

Windows (PowerShell):

```powershell
git clone https://github.com/Atlasi7actual/MegamanV1.git
cd MegamanV1
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

macOS / Linux:

```bash
git clone https://github.com/Atlasi7actual/MegamanV1.git && cd MegamanV1
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. To change the port, set `LORAIN_PORT` before starting.

### Get a base model

The app never downloads models on its own. Fetch one into `models/`:

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct
```

Then press **Scan Now** and **Connect Model**.

## Local folders

| Folder | Contents | In git? |
|---|---|---|
| `models/` | Downloaded base models | No |
| `data/` | `.txt` / `.data` corpora | Yes (`input.txt`, `input_imperative.txt`) |
| `adapters/<run>/` | One folder per training run, plus `training_run.json` | No |
| `merged_models/` | Standalone merged models | No |
| `gguf_exports/` | GGUF files from **GGUF Export** | No |
| `eval_rubrics/` | Custom JSON rubrics | Yes |
| `eval_reports/` | Timestamped rubric results | No |

Existing run, merge, and export names are rejected rather than overwritten.

### Included corpus and rubrics

- `data/input.txt` holds about 200 prompt/response pairs on Linux and Windows command-line flags, fixed constants (ports, signals, exit codes, permission bits), and "what must happen first" prerequisites. All answers use one pipe-delimited shape: `Label: X | 1. … | Outcome: …`.
- `data/input_imperative.txt` is an older, smaller corpus in imperative-instruction form, made with `make_imperative_corpus.py`.
- `eval_rubrics/held_out_inputs.json` holds 34 questions on facts that are deliberately **not** in the corpus. It measures generalization rather than recall. The other rubrics overlap the corpus on purpose.

## Corpus format

Each example is one user block followed by one response block:

```text
<USER_PROMPT>Explain LoRA briefly.</USER_PROMPT>
<IDEAL_RESPONSE>LoRA trains a small low-rank update while keeping the base weights frozen.</IDEAL_RESPONSE>
```

Use **Validate Dataset** before training. It parses the pairs, tokenizes them with the model's chat template, reports min/average/max token lengths and how many examples were truncated at **Max sequence length**, and shows the exact formatted conversation.

With **Mask &lt;USER_PROMPT&gt; loss** on, prompt and template tokens get label `-100`, so only response tokens are trained. A pair with no response tokens left after truncation is rejected.

## Training

- **Start Training** checks and tokenizes the corpus first, then trains in a background thread.
- New adapters use PEFT LoRA. The native `LoRALinear` fallback is used if `peft` cannot be imported, or when resuming a folder saved in the fallback format (`lorain_config.json`).
- **Resume / stack existing adapter** continues from a folder in `adapters/`. Fallback adapters must match rank, alpha, dropout, and target modules. PEFT adapters keep their saved architecture.
- **Stop & Save Adapter** stops at the next safe step boundary and saves. It never kills the process.
- Training and generation share one model lock, so generation waits while training runs.
- **Keep best validation checkpoint** restores the weights from the lowest validation loss before saving.
- **Merge** writes a new full model under `merged_models/`. It consumes the in-memory adapter, so resume the run before generating from it again.
- **GGUF Export** merges a copy of the adapter, converts it with a local [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout (`convert_hf_to_gguf.py`, plus `llama-quantize` for Q4_K_M/Q5_K_M/Q8_0), and then restores the adapter. Set the checkout folder in Controls or with `LLAMA_CPP_DIR`. It must be a local folder; network-share paths are refused.

### Telemetry

- The loss chart plots mean training loss per optimizer step and token-weighted validation loss. The legend shows the latest loss, its perplexity (`e^loss`), and the step.
- The **Gradient Stream** charts total, LoRA A, LoRA B, and pre-clip gradient norms, with a per-layer list.
- **Diagnostic Readouts** show four live values:
  - **Best Val PPL** and the step it occurred at
  - **Overfit Delta** (`val_loss − train_loss`; positive and growing suggests overfitting)
  - **Clipped Rate**: the share of steps whose gradient norm hit **Grad clip (max norm)**, plus a **0-Grad Modules** count of LoRA projections that got no gradient
  - **Val Token Acc**: exact next-token match on validation response tokens

  Final values are saved to `adapters/<run>/training_run.json`.

## Controls reference

| Group | Controls |
|---|---|
| Model | Model folder or Hugging Face ID, **Connect Model**, **Scan Now**, auto-scan (every 30 s), **Offline lock** (on by default; sets `local_files_only=True`) |
| Run | Adapter run name, Resume / stack existing adapter |
| LoRA architecture | Rank (2–32), Alpha, LoRA dropout (0–0.5), target modules (q/k/v/o on by default; gate/up/down optional) |
| Training | Corpus file, Epochs, Max steps (0 = use epochs), Batch size, Grad accumulation, Max sequence length, Validation fraction, Evaluate every N steps, Learning rate, LR schedule (cosine / linear / constant), Min LR ratio, Weight decay, Warmup steps, Grad clip (max norm; 0 = off), Seed |
| Compute | Device & precision (Auto, CPU float32, CUDA bfloat16 / float16) |
| Options | Mask &lt;USER_PROMPT&gt; loss, Keep best validation checkpoint |
| Generation | Generation mode (Side-by-Side Base vs. LoRA / LoRA Adapter Only / Frozen Base Only), adapter strength (0–1.5), max new tokens, temperature, top-k, top-p, repetition penalty, comma-separated stop strings |

The full-window Adapter Network is a representative connectome of transformer layers and LoRA A/B paths. Drag to pan, scroll or use the buttons to zoom, and click a node to inspect activations, shapes, and gradient norms.

The bottom dock opens Controls, Dataset, Telemetry, and Inference as in-page panels. **Open Window** detaches a panel into its own browser window (allow popups for the local app).

## Automatic rubric evaluation

The **Automatic Rubric Eval** tab runs a rubric against a saved adapter and its base model with greedy decoding (`temperature=0`), using the same prompt and token limit for both. An answer passes when it:

- is at least 12 characters long,
- contains every `required_all` keyword and `required_regex_all` pattern,
- contains at least one `required_any` keyword or `required_regex_any` pattern, when those are set,
- contains no `forbidden` substring and no `forbidden_regex` match.

Results show Base and LoRA pass rates, per-category scores, and each failed question with both answers. A JSON report is saved to `eval_reports/`.

**Grading mode** sits next to *Max new tokens per answer*:

- **Strict** (default) matches every anchor exactly, ignoring case.
- **Lenient** also accepts a built-in list of up to 4 synonyms per prose anchor, so `numeric` also matches `no dns`. CLI flags, ports, numbers, and exit codes always stay exact, and regex and forbidden terms are never expanded. When a synonym rescues an anchor, the note says so, e.g. `PASS (lenient: numeric->no dns)`.

The mode is stored as `grading_mode` in the report.

The built-in 12-question rubric is a smoke test, not a benchmark. Keep evaluation questions out of the training data. Keyword matches show that expected terms appear, not that an answer is correct.

Command-line use:

```powershell
python eval_rubric.py --base-model-dir models/your-model --adapter-dir adapters/your-run --rubric eval_rubrics/held_out_inputs.json --grading-mode strict
```

A rubric is a non-empty JSON list. Each item needs a unique `id`, a `category`, a `prompt`, and at least one required keyword or regex. The keyword fields are `required_all`, `required_any`, and `forbidden`. The regex fields are `required_regex_all`, `required_regex_any`, and `forbidden_regex`. Invalid regexes are rejected before the model loads. Loading is offline by default; `--allow-online` opts out.

## Corpus tools

These standalone scripts are run by hand and are not used by the app. Each one documents its options in its module docstring.

| Script | What it does | Reads → writes |
|---|---|---|
| `copilot_corpus_correct.py [file]` | Puts exactly one blank line between pairs. Text inside the tags is untouched. | Edits the file **in place**; default is `./input.txt`, so pass `data/input.txt` explicitly. |
| `scrub_corpus.py` | Extracts tagged pairs from a messy raw file, drops duplicate prompts, and replaces IPv4 addresses with `<TARGET_IP>`. The IP scrub also replaces facts like `127.0.0.1`; use it on raw captures only. | `data/raw_v1_v5.txt` → `data/v1_v5_clean.txt` |
| `fix_and_clean_corpus.py` | One-off repair for a corpus where a shell expanded `$1`/`$?` inside PowerShell answers; also deduplicates. The fixes are hard-coded. | `data/raw_backup.txt` → **overwrites `data/input.txt`**. Back up first. |
| `make_imperative_corpus.py` | Rewrites question prompts as instructions ("Explain the -t flag in ss.") and splits combined-flag answers into per-flag pairs, with options for phrasing variants and rubric conversion. It targets the older `Flag: … \| Effect: …` answer shape; on the current corpus most pairs pass through only reworded. Use `--dry-run` first. | `./input.txt` → `./input_imperative.txt` by default |

## Tests

```bash
python -m unittest discover -s tests -t .
```

The suite covers dataset parsing, the LoRA math, the training diagnostics, rubric grading, GGUF export, panel windows, and the request-security guards. It needs no model download.

## Troubleshooting

- **Model folder does not exist:** download the model into `models/` (see *Get a base model*), then press **Scan Now**.
- **Target modules not found:** choose modules that match the model's actual linear layer names.
- **CUDA/precision error:** choose Auto Detect or CPU float32, or a precision your GPU supports.
- **Out of memory:** lower the batch size or max sequence length, and raise grad accumulation to keep the effective batch size.
- **"Requests must use Content-Type: application/json" (415):** you called the API from a script without a JSON header. Send `Content-Type: application/json`.

## Security

This is a single-user local tool with no login. It binds to `127.0.0.1` only. A web page open in your browser can still try to send requests to localhost, so the app also:

- answers only to `127.0.0.1`, `localhost`, or `[::1]` in the Host header (blocks DNS rebinding),
- refuses state-changing requests whose `Origin` is not the workbench itself, or whose `Sec-Fetch-Site` is `cross-site` or `same-site`,
- accepts only `application/json` bodies, so other sites cannot send "simple" cross-site POSTs,
- refuses network-share (UNC) paths for the model folder and the llama.cpp folder, whose converter script gets executed.

What it still trusts: anything already on your disk. Model folders, adapters, and the llama.cpp checkout are loaded or executed as given, so only use files from sources you trust. Fallback adapters load with `torch.load(weights_only=True)`. Other accounts on the same computer can reach the port; do not run it on a shared machine.

## License

Code: [MIT](./LICENSE) © 2026 Atlasi7actual.

Models and adapters are not included. Adapters you train inherit the base model's license: for Llama 3.2, published derivatives must be named starting with "Llama", show "Built with Llama", and include the license and Acceptable Use Policy. Qwen2.5 is Apache-2.0.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for formulas, module boundaries, endpoint contracts, and implementation details.
