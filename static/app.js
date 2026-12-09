/** Client-side controls, telemetry rendering, and interactive neural connectome. */

const $ = (selector) => document.querySelector(selector);
const canvas = $("#board-canvas");
const board = canvas.getContext("2d");
const chart = $("#loss-chart");
const chartContext = chart.getContext("2d");
const gradientChart = $("#gradient-chart");
const gradientChartContext = gradientChart.getContext("2d");
const POPOUT_MENUS = [
  ["controls-menu-button", "control-rail"],
  ["dataset-menu-button", "validator-panel"],
  ["telemetry-menu-button", "telemetry-panel"],
  ["inference-menu-button", "generator-panel"],
];
const viewState = {
  zoom: 1,
  panX: 0,
  panY: 0,
  dragging: false,
  pointer: null,
  pulse: true,
  animation: 0,
  phase: 0,
  nodes: [],
  activations: {},
  gradients: {},
  activityItems: [],
  activityStartedAt: 0,
  loss: [],
  gradHistory: [],
  estimate: null,
  knownModels: new Set(),
  activeMenuButton: null,
  detachedWindows: new Map(),
};
const panelWindow = document.body.dataset.panelWindow || "";

/** Display a temporary status toast. */
function toast(message, isError = false) {
  const element = $("#toast");
  element.textContent = message;
  element.style.borderColor = isError ? "#be123c" : "#155e75";
  element.classList.add("visible");
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => element.classList.remove("visible"), 4200);
}

/** Make an API request and convert backend errors into explicit exceptions. */
async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const result = await response.json();
  if (!response.ok || result.ok === false) {
    throw new Error(result.error || `Request failed (${response.status}).`);
  }
  return result;
}

/** Return the selected module names for this adapter configuration. */
function selectedTargets() {
  return [...document.querySelectorAll('input[name="target"]:checked')].map((item) => item.value);
}

/** Collect all current UI values into the backend training payload. */
function readSettings() {
  const [deviceMode, precision] = $("#device-mode").value.split("|");
  return {
    model_path: $("#model-path").value.trim() || $("#model-select").value,
    local_files_only: $("#offline-only").checked,
    device_mode: deviceMode,
    precision,
    rank: Number($("#rank").value),
    alpha: Number($("#alpha").value),
    dropout: Number($("#dropout").value),
    target_modules: selectedTargets(),
    corpus_file: $("#corpus-select").value,
    epochs: Number($("#epochs").value),
    max_steps: Number($("#max-steps").value),
    batch_size: Number($("#batch-size").value),
    gradient_accumulation_steps: Number($("#grad-accum").value),
    max_seq_len: Number($("#max-seq-len").value),
    validation_fraction: Number($("#validation-fraction").value),
    evaluate_every_steps: Number($("#eval-steps").value),
    learning_rate: Number($("#learning-rate").value),
    lr_schedule: $("#lr-schedule").value,
    min_lr_ratio: Number($("#min-lr-ratio").value),
    weight_decay: Number($("#weight-decay").value),
    warmup_steps: Number($("#warmup-steps").value),
    max_grad_norm: Number($("#max-grad-norm").value),
    seed: Number($("#seed").value),
    save_best_checkpoint: $("#save-best-checkpoint").checked,
    mask_user_prompt: $("#mask-prompt").checked,
  };
}

/** Populate a select menu without interpreting option text as HTML. */
function setOptions(select, values, placeholder) {
  const previous = select.value;
  select.replaceChildren();
  if (!values.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = placeholder;
    select.append(option);
    return;
  }
  values.forEach((value) => {
    const option = document.createElement("option");
    option.value = typeof value === "string" ? value : value.name;
    option.textContent = typeof value === "string" ? value : value.name;
    select.append(option);
  });
  if (values.some((value) => (typeof value === "string" ? value : value.name) === previous)) {
    select.value = previous;
  }
}

/** Add the built-in set and discovered local JSON rubrics to the selector. */
function setRubricOptions(files) {
  const select = $("#evaluation-rubric");
  const previous = select.value;
  select.replaceChildren();
  const builtIn = document.createElement("option");
  builtIn.value = "";
  builtIn.textContent = "Built-in starter rubric (12 prompts)";
  select.append(builtIn);
  files.forEach((filename) => {
    const option = document.createElement("option");
    option.value = filename;
    option.textContent = filename;
    select.append(option);
  });
  if (files.includes(previous)) select.value = previous;
}

/** Fill the A/B Generator adapter menu: active in-memory adapter first, then saved ones. */
function setGeneratorAdapterOptions(adapters, activeSource = null) {
  const select = $("#generator-adapter");
  const previous = select.value;
  const hadSelection = select.options.length > 0;
  select.replaceChildren();
  const active = document.createElement("option");
  active.value = "";
  active.textContent = "Active in-memory adapter (current training run)";
  select.append(active);
  adapters.forEach((adapter) => {
    const option = document.createElement("option");
    option.value = adapter.name;
    option.textContent = activeSource && adapter.path === activeSource ? `${adapter.name} (loaded)` : adapter.name;
    select.append(option);
  });
  const names = adapters.map((adapter) => adapter.name);
  if (hadSelection && (previous === "" || names.includes(previous))) {
    select.value = previous;
  } else if (names.length) {
    // First population: prefer a saved adapter over an engine that may hold none.
    select.value = names[0];
  }
}

/** Apply one adapter list to every adapter selector in the workbench. */
function applyAdapterLists(adapters, activeSource = null) {
  setOptions($("#adapter-select"), adapters, "No saved adapters found");
  setOptions($("#evaluation-adapter"), adapters, "No saved adapters found");
  setGeneratorAdapterOptions(adapters, activeSource);
}

/** Rescan adapters/ so newly saved adapters (e.g. MegamanLL2) appear immediately. */
async function refreshAdapters({ quiet = true } = {}) {
  try {
    const result = await api("/api/adapters");
    applyAdapterLists(result.adapters || [], result.active_adapter_source);
    if (!quiet) toast(`Found ${result.adapters.length} saved adapter(s).`);
  } catch (error) {
    if (!quiet) toast(`Adapter scan failed: ${error.message}`, true);
  }
}

/** Ask before connecting a newly discovered local model. */
async function offerNewModels(models) {
  if (!models.length) return;
  if (models.length > 1) {
    toast(`Found ${models.length} new model folders. Choose one and press Connect Model.`);
    return;
  }
  const modelPath = models[0];
  if (window.confirm(`Found local model "${modelPath}". Connect to it now?`)) {
    $("#model-select").value = modelPath;
    $("#model-path").value = modelPath;
    await connectModel(true);
  }
}

/** Refresh local model, adapter, corpus, and rubric selectors. */
async function scanFolders({ quiet = false } = {}) {
  const button = $("#scan-button");
  button.disabled = true;
  $("#last-model-scan").textContent = "Scanning...";
  try {
    const result = await api("/api/scan", { method: "POST", body: "{}" });
    const newlyFound = result.models.filter((model) => !viewState.knownModels.has(model));
    setOptions($("#model-select"), result.models, "No local model folders found");
    applyAdapterLists(result.adapters);
    setOptions($("#corpus-select"), result.corpora, "Place a tagged file in data/");
    setRubricOptions(result.rubrics || []);
    if (!$("#model-path").value && result.models.length) {
      $("#model-path").value = result.models[0];
      updateEstimate();
    }
    if (!$("#corpus-select").value && result.corpora.includes("input.txt")) {
      $("#corpus-select").value = "input.txt";
    }
    viewState.knownModels = new Set(result.models);
    $("#last-model-scan").textContent = new Date().toLocaleTimeString();
    updateAdapterAvailability();
    if (newlyFound.length) await offerNewModels(newlyFound);
    if (!quiet) toast("Local folders scanned.");
  } catch (error) {
    $("#last-model-scan").textContent = `Failed at ${new Date().toLocaleTimeString()}`;
    throw error;
  } finally {
    button.disabled = false;
  }
}

/** Load initial options and restore the latest telemetry snapshot. */
async function initialize() {
  try {
    const result = await api("/api/bootstrap");
    setOptions($("#model-select"), result.models, "No local model folders found");
    applyAdapterLists(result.adapters);
    setOptions($("#corpus-select"), result.corpora, "Place a tagged file in data/");
    setRubricOptions(result.rubrics || []);
    viewState.knownModels = new Set(result.models);
    if (!$("#model-path").value && result.models.length) {
      $("#model-path").value = result.models[0];
    }
    if (result.corpora.includes("input.txt")) $("#corpus-select").value = "input.txt";
    $("#last-model-scan").textContent = new Date().toLocaleTimeString();
    $("#connection-state").textContent = "LOCAL API CONNECTED";
    $("#connection-state").className = "pill active";
    renderStatus(result.status);
    renderModelConnection(result.status);
    if (result.status?.logs) result.status.logs.forEach(appendLog);
    renderSystem(result.system);
    updateAdapterAvailability();
    await updateEstimate();
    connectEvents();
    pollTelemetry();
    window.setInterval(pollTelemetry, 3000);
    if (!panelWindow) {
      window.setInterval(() => {
        if ($("#auto-scan").checked) {
          scanFolders({ quiet: true }).catch((error) => toast(`Auto-scan failed: ${error.message}`, true));
        }
      }, 30000);
    }
    resizeCanvases();
    window.addEventListener("resize", resizeCanvases);
    if (!panelWindow) drawLoop();
    if (!panelWindow && result.models.length === 1 && result.status?.model_connection !== "connected") {
      await offerNewModels(result.models);
    } else if (!panelWindow && result.models.length > 1 && result.status?.model_connection !== "connected") {
      toast(`Found ${result.models.length} local models. Select one, then press Connect Model.`);
    }
  } catch (error) {
    $("#connection-state").textContent = "API ERROR";
    $("#connection-state").className = "pill error";
    toast(error.message, true);
  }
}

/** Confirm and request an asynchronous connection to the selected base model. */
async function connectModel(alreadyConfirmed = false) {
  const settings = readSettings();
  if (!settings.model_path) {
    toast("Choose a detected model or enter a local folder/model ID first.", true);
    return;
  }
  if (!alreadyConfirmed && !window.confirm(`Connect to "${settings.model_path}"? This loads the model into memory.`)) {
    return;
  }
  const button = $("#connect-model-button");
  button.disabled = true;
  renderModelConnection({ model_connection: "connecting", connected_model: settings.model_path });
  try {
    const result = await api("/api/model/connect", {
      method: "POST",
      body: JSON.stringify(settings),
    });
    toast(`Loading ${result.model_path} in the background.`);
  } catch (error) {
    button.disabled = false;
    renderModelConnection({ model_connection: "error", model_error: error.message });
    toast(error.message, true);
  }
}

/** Update resume controls when the user toggles resume mode. */
function updateAdapterAvailability() {
  $("#adapter-select").disabled = !$("#resume-adapter").checked;
}

/** Fetch config-level parameter estimates after model selection changes. */
async function updateEstimate() {
  const settings = readSettings();
  if (!settings.model_path || !settings.target_modules.length) {
    viewState.estimate = null;
    updateParameterBadge();
    return;
  }
  try {
    settings.rank = 8;
    viewState.estimate = await api("/api/estimate", {
      method: "POST",
      body: JSON.stringify(settings),
    });
    updateParameterBadge();
  } catch (error) {
    viewState.estimate = null;
    $("#parameter-badge").textContent = `Parameter estimate unavailable: ${error.message}`;
  }
}

/** Recalculate the visible adapter parameter estimate from current dials. */
function updateParameterBadge(actual = null) {
  const badge = $("#parameter-badge");
  if (actual && actual.trainable !== undefined) {
    badge.textContent = `Trainable ${actual.trainable.toLocaleString()} / total ${actual.total.toLocaleString()} (${actual.percent}% trainable)`;
    return;
  }
  const estimate = viewState.estimate;
  if (!estimate) {
    badge.textContent = "Trainable / total parameters: estimate pending";
    return;
  }
  const trainable = Math.round(estimate.trainable_estimate * Number($("#rank").value) / 8);
  const percent = (100 * trainable / Math.max(estimate.total_estimate, 1)).toFixed(4);
  badge.textContent = `Estimated ${trainable.toLocaleString()} / ${estimate.total_estimate.toLocaleString()} (${percent}% trainable)`;
}

/** Render dataset token statistics and the exact chat-template preview. */
function renderDataset(stats, preview) {
  $("#pair-count").textContent = stats.pair_count;
  $("#length-min").textContent = stats.min_tokens;
  $("#length-avg").textContent = stats.avg_tokens;
  $("#length-max").textContent = stats.max_tokens;
  $("#truncated-count").textContent = stats.truncated_count;
  $("#dataset-warnings").textContent = (stats.warnings || []).join(" ");
  $("#formatted-preview").textContent = preview || stats.previews?.[0]?.formatted || "No preview available.";
  $("#dataset-status").textContent = stats.warnings?.length ? "VALID · WARNINGS" : "VALID";
  $("#dataset-status").className = stats.warnings?.length ? "pill warn" : "pill active";
}

/** Validate the currently selected corpus before the training worker starts. */
async function validateDataset() {
  const button = $("#validate-button");
  button.disabled = true;
  try {
    const result = await api("/api/validate", {
      method: "POST",
      body: JSON.stringify(readSettings()),
    });
    renderDataset(result.stats, result.formatted_preview);
    toast(`Validated ${result.stats.pair_count} training pairs.`);
  } catch (error) {
    $("#dataset-status").textContent = "VALIDATION ERROR";
    $("#dataset-status").className = "pill error";
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

/** Start a validated training run in the Flask background worker. */
async function startTraining() {
  const button = $("#start-button");
  button.disabled = true;
  try {
    const payload = {
      ...readSettings(),
      run_name: $("#run-name").value.trim(),
      resume_adapter: $("#resume-adapter").checked,
      adapter_name: $("#adapter-select").value,
    };
    const result = await api("/api/train/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (result.dataset) renderDataset(result.dataset, result.dataset.previews?.[0]?.formatted);
    viewState.loss = [];
    viewState.gradHistory = [];
    viewState.gradients = {};
    drawChart();
    drawGradientChart();
    renderGradientStream({});
    $("#training-state").textContent = "STARTING";
    $("#training-state").className = "pill warn";
    $("#stop-button").disabled = false;
    toast(`Training run "${result.run_name}" started.`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

/** Request a graceful stop; the worker saves the adapter after its current batch. */
async function stopTraining() {
  try {
    await api("/api/train/stop", { method: "POST", body: "{}" });
    $("#training-state").textContent = "STOPPING";
    $("#training-state").className = "pill warn";
    $("#stop-button").disabled = true;
  } catch (error) {
    toast(error.message, true);
  }
}

/** Merge the active adapter to a distinct standalone model output directory. */
async function mergeAdapter() {
  const base = $("#run-name").value.trim() || "lorain-merged";
  const mergedName = `${base.slice(0, 56)}-merged`;
  const strength = Number($("#merge-strength").value);
  try {
    const result = await api("/api/merge", {
      method: "POST",
      body: JSON.stringify({ run_name: mergedName, adapter_strength: strength }),
    });
    toast(`Merged model saved to ${result.path} (strength ${strength.toFixed(2)})`);
    await scanFolders();
  } catch (error) {
    toast(error.message, true);
  }
}

/** Export one or more GGUF quantizations without losing the active adapter. */
async function exportGguf() {
  const button = $("#export-gguf-button");
  const quantizations = [...document.querySelectorAll('input[name="gguf-quantization"]:checked')]
    .map((item) => item.value);
  if (!quantizations.length) {
    toast("Select at least one GGUF quantization.", true);
    return;
  }
  button.disabled = true;
  try {
    const result = await api("/api/export/gguf", {
      method: "POST",
      body: JSON.stringify({
        export_name: $("#gguf-export-name").value.trim(),
        llama_cpp_path: $("#llama-cpp-path").value.trim(),
        quantizations,
        adapter_strength: Number($("#merge-strength").value),
      }),
    });
    $("#gguf-export-status").textContent =
      `Queued ${result.quantizations.join(", ")} for ${result.export_name}.`;
    $("#gguf-export-status").className = "gguf-export-status";
    toast(`GGUF export "${result.export_name}" queued.`);
  } catch (error) {
    button.disabled = false;
    $("#gguf-export-status").textContent = error.message;
    $("#gguf-export-status").className = "gguf-export-status error";
    toast(error.message, true);
  }
}

/** Effective adapter strength: 0 when the bypass toggle is on. */
function effectiveStrength() {
  return $("#bypass-lora").checked ? 0 : Number($("#adapter-strength").value);
}

/** Label for the generate button in the current generation mode. */
function generateButtonLabel() {
  return { compare: "Generate Comparison", lora: "Generate with LoRA", base: "Generate with Frozen Base" }[$("#compare-mode").value];
}

/** Sync result cards, strength controls, and hint text to the selected mode/bypass. */
function updateGenerationModeUI() {
  const mode = $("#compare-mode").value;
  const bypass = $("#bypass-lora").checked;
  $("#base-result").hidden = mode === "lora";
  $("#lora-result").hidden = mode === "base";
  $("#adapter-strength").disabled = bypass || mode === "base";
  $("#bypass-lora").disabled = mode === "base";
  $("#strength-value").textContent = effectiveStrength().toFixed(2);
  if (!$("#generate-button").disabled) $("#generate-button").textContent = generateButtonLabel();
  const hints = {
    compare: bypass
      ? "1 CPU pass: LoRA is bypassed, so both cards show the frozen base output."
      : "2 CPU passes: LoRA adapter, then the frozen base with disable_adapter().",
    lora: bypass
      ? "1 CPU pass with LoRA bypassed via disable_adapter() (equivalent to the base)."
      : "1 CPU pass through the LoRA adapter only.",
    base: "1 CPU pass through the frozen base only; no adapter is loaded for this.",
  };
  $("#generation-mode-hint").textContent = hints[mode];
}

/** Run one generation in the selected mode and render the requested outputs. */
async function generateComparison() {
  const button = $("#generate-button");
  const mode = $("#compare-mode").value;
  const adapterName = $("#generator-adapter").value;
  button.disabled = true;
  button.textContent = adapterName && mode !== "base" ? `Loading ${adapterName} & generating…` : "Generating…";
  try {
    const settings = readSettings();
    const result = await api("/api/generate", {
      method: "POST",
      body: JSON.stringify({
        prompt: $("#generation-prompt").value,
        mode,
        compare: mode === "compare",
        adapter_name: adapterName,
        model_path: settings.model_path,
        local_files_only: settings.local_files_only,
        device_mode: settings.device_mode,
        precision: settings.precision,
        adapter_strength: effectiveStrength(),
        max_new_tokens: Number($("#max-new-tokens").value),
        temperature: Number($("#temperature").value),
        top_k: Number($("#top-k").value),
        top_p: Number($("#top-p").value),
        repetition_penalty: Number($("#repetition-penalty").value),
        stop_sequences: $("#stop-sequences").value.split(",").map((item) => item.trim()).filter(Boolean),
      }),
    });
    $("#base-result pre").textContent = result.base ?? "Frozen base pass skipped in this mode.";
    $("#lora-result pre").textContent = result.lora ?? "LoRA pass skipped in this mode.";
    $("#lora-result h3").textContent = result.lora_bypassed
      ? "LoRA Adapter (bypassed · 0.00)"
      : `LoRA Adapter${result.adapter_name ? ` · ${result.adapter_name}` : ""} (${Number(result.adapter_strength ?? 1).toFixed(2)})`;
    if (result.activations) viewState.activations = result.activations;
    if (result.nodes) viewState.nodes = result.nodes;
    toast("Generation completed.");
    if (adapterName) refreshAdapters();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = generateButtonLabel();
  }
}

/** Ask the backend to halt the rubric run after the prompt currently in flight. */
async function stopRubricEvaluation() {
  const button = $("#stop-evaluation-button");
  button.disabled = true;
  button.textContent = "Stopping after current prompt…";
  try {
    await api("/api/evaluate/stop", { method: "POST", body: "{}" });
    $("#rubric-state").textContent = "STOPPING";
    $("#rubric-state").className = "pill warn";
    toast("Stop requested; partial results will be reported after the current prompt.");
  } catch (error) {
    button.textContent = "Stop Evaluation";
    toast(error.message, true);
  }
}

/** Start a deterministic rubric evaluation for the selected saved adapter. */
async function runRubricEvaluation() {
  const button = $("#evaluate-rubric-button");
  button.disabled = true;
  button.textContent = "Queueing evaluation…";
  let queued = false;
  try {
    const settings = readSettings();
    const result = await api("/api/evaluate/rubric", {
      method: "POST",
      body: JSON.stringify({
        model_path: settings.model_path,
        local_files_only: settings.local_files_only,
        device_mode: settings.device_mode,
        precision: settings.precision,
        adapter_name: $("#evaluation-adapter").value,
        rubric_file: $("#evaluation-rubric").value,
        max_new_tokens: Number($("#evaluation-max-tokens").value),
        grading_mode: $("#evaluation-grading-mode").value,
      }),
    });
    queued = true;
    $("#rubric-base-score").textContent = "—";
    $("#rubric-lora-score").textContent = "—";
    $("#rubric-fail-count").textContent = "—";
    $("#rubric-results").replaceChildren();
    $("#rubric-state").textContent = "EVALUATING";
    $("#rubric-state").className = "pill warn";
    button.textContent = "Evaluation Running…";
    $("#stop-evaluation-button").disabled = false;
    $("#stop-evaluation-button").textContent = "Stop Evaluation";
    $("#rubric-report-path").textContent = `Running ${result.rubric_count} deterministic prompts…`;
    $("#evaluation-progress-bar").style.width = "0%";
    toast(`Rubric evaluation started for "${result.adapter_name}".`);
  } catch (error) {
    $("#rubric-state").textContent = "ERROR";
    $("#rubric-state").className = "pill error";
    toast(error.message, true);
  } finally {
    button.disabled = queued;
    if (!queued) button.textContent = "Run Base vs. LoRA Rubric";
  }
}

/** Render pass rates, category summaries, failures, and exact A/B outputs. */
function renderEvaluationReport(report) {
  if (!report) return;
  const partial = Boolean(report.cancelled);
  const completed = report.completed_count ?? report.items.length;
  const total = report.rubric_count ?? report.items.length;
  $("#rubric-state").textContent = partial ? `STOPPED ${completed}/${total}` : "COMPLETE";
  $("#rubric-state").className = partial ? "pill warn" : "pill active";
  $("#rubric-base-score").textContent = `${report.base.passed}/${report.base.total} · ${Number(report.base.pass_percent).toFixed(1)}%`;
  $("#rubric-lora-score").textContent = `${report.lora.passed}/${report.lora.total} · ${Number(report.lora.pass_percent).toFixed(1)}%`;
  $("#rubric-fail-count").textContent = String(report.failed_items.length);
  const mode = report.grading_mode === "lenient" ? "Lenient" : "Strict";
  $("#rubric-report-path").textContent = partial
    ? `Partial report (${completed}/${total} prompts, ${mode} grading): ${report.report_path}`
    : `JSON report (${mode} grading): ${report.report_path}`;
  $("#evaluation-progress-bar").style.width = `${(100 * completed) / Math.max(total, 1)}%`;
  $("#evaluate-rubric-button").disabled = false;
  $("#evaluate-rubric-button").textContent = "Run Base vs. LoRA Rubric";
  $("#stop-evaluation-button").disabled = true;
  $("#stop-evaluation-button").textContent = "Stop Evaluation";

  const results = $("#rubric-results");
  results.replaceChildren();
  Object.entries(report.lora.categories || {}).forEach(([category, score]) => {
    const summary = document.createElement("div");
    summary.className = "rubric-category";
    summary.textContent = `${category}: ${score.passed}/${score.total} · ${Number(score.pass_percent).toFixed(1)}% LoRA pass`;
    results.append(summary);
  });
  report.items.forEach((item) => {
    const details = document.createElement("details");
    details.className = `rubric-item ${item.lora_passed ? "" : "failed"}`;
    const summary = document.createElement("summary");
    summary.textContent = `${item.item_id} · Base ${item.base_passed ? "PASS" : "FAIL"} · LoRA ${item.lora_passed ? "PASS" : "FAIL"} — ${item.prompt}`;
    details.append(summary);
    const content = document.createElement("div");
    content.className = "rubric-item-content";
    const notes = document.createElement("p");
    notes.textContent = `Base: ${item.base_notes} | LoRA: ${item.lora_notes}`;
    content.append(notes);
    [
      { title: "Frozen Base", text: item.base_output },
      { title: "LoRA Adapter", text: item.lora_output },
    ].forEach((output) => {
      const box = document.createElement("div");
      box.className = "rubric-output";
      const heading = document.createElement("b");
      heading.textContent = output.title;
      const text = document.createElement("pre");
      text.textContent = output.text;
      box.append(heading, text);
      content.append(box);
    });
    details.append(content);
    results.append(details);
  });
}

/** Open a resumable server-sent event stream for step and activity updates. */
function connectEvents() {
  const source = new EventSource("/api/events");
  source.onmessage = (message) => {
    try {
      renderEvent(JSON.parse(message.data));
    } catch (error) {
      toast(`Telemetry event could not be read: ${error.message}`, true);
    }
  };
  source.onerror = () => {
    $("#connection-state").textContent = "RECONNECTING";
    $("#connection-state").className = "pill warn";
  };
  source.onopen = () => {
    $("#connection-state").textContent = "LIVE";
    $("#connection-state").className = "pill active";
  };
}

/** Route one telemetry event into the relevant UI panels. */
function renderEvent(event) {
  if (event.type === "log") appendLog(event);
  if (event.type === "metrics") {
    recordLossPoint({
      step: event.step,
      train: event.train_loss,
      validation: event.validation_loss,
    });
    if (viewState.loss.length > 300) viewState.loss.shift();
    viewState.gradHistory.push({
      total: Number(event.grad_norm_total || 0),
      lora_a: Number(event.grad_norm_a || 0),
      lora_b: Number(event.grad_norm_b || 0),
      raw: Number(event.grad_norm_raw || 0),
      clipped: Boolean(event.grad_clipped),
    });
    if (viewState.gradHistory.length > 300) viewState.gradHistory.shift();
    viewState.activations = event.activations || {};
    viewState.gradients = event.gradients || {};
    viewState.nodes = event.nodes || viewState.nodes;
    if (event.item_ids?.length) setActivityItems(event.item_ids);
    renderStatus(event);
    if (event.parameter_counts) updateParameterBadge(event.parameter_counts);
    drawChart();
    drawGradientChart();
    renderGradientStream(event);
  }
  if (event.type === "validation") {
    recordLossPoint({
      step: event.step,
      validation: event.validation_loss,
    });
    renderDiagnostics(event);
    drawChart();
  }
  if (event.type === "status") renderStatus(event);
  if (event.type === "evaluation_progress") {
    setActivityItems([event.item_id]);
    const percent = 100 * Number(event.progress || 0);
    if ($("#rubric-state").textContent !== "STOPPING") {
      $("#rubric-state").textContent = `EVALUATING ${event.step}/${event.total}`;
    }
    $("#rubric-state").className = "pill warn";
    $("#rubric-report-path").textContent = `Current question: ${event.item_id}`;
    $("#evaluation-progress-bar").style.width = `${percent}%`;
  }
  if (event.type === "evaluation_complete") renderEvaluationReport(event.report);
}

/** Add or update the loss sample for an actual optimizer step. */
function recordLossPoint(point) {
  const step = Number(point.step);
  if (!Number.isFinite(step)) return;
  const train = point.train == null ? null : Number(point.train);
  const validation = point.validation == null ? null : Number(point.validation);
  const existing = viewState.loss.find((sample) => sample.step === step);
  if (existing) {
    if (Number.isFinite(train)) existing.train = train;
    if (Number.isFinite(validation)) existing.validation = validation;
    return;
  }
  viewState.loss.push({
    step,
    train: Number.isFinite(train) ? train : null,
    validation: Number.isFinite(validation) ? validation : null,
  });
  viewState.loss.sort((left, right) => left.step - right.step);
}

/** Start a color-coded visual pass for the active training or evaluation items. */
function setActivityItems(itemIds) {
  viewState.activityItems = itemIds.map((id) => {
    const text = String(id);
    let hash = 0;
    for (let index = 0; index < text.length; index += 1) {
      hash = (hash * 31 + text.charCodeAt(index)) >>> 0;
    }
    return { id: text, color: `hsl(${hash % 360}, 85%, 68%)` };
  });
  viewState.activityStartedAt = performance.now();
}

/** Render training state, progress, and scalar metrics from a status object. */
function renderStatus(status) {
  if (!status) return;
  renderModelConnection(status);
  const state = String(status.state || "idle").toUpperCase();
  $("#training-state").textContent = state;
  // Newly saved adapters (training finished/stopped) should show up without a manual scan.
  if (viewState.lastState && viewState.lastState !== state && ["COMPLETED", "STOPPED"].includes(state)) {
    refreshAdapters();
  }
  viewState.lastState = state;
  $("#training-state").className = `pill ${["TRAINING", "COMPLETED", "STOPPED", "EVALUATION_COMPLETED", "EVALUATION_STOPPED"].includes(state) ? "active" : ["ERROR"].includes(state) ? "error" : state === "EVALUATING" ? "warn" : "muted"}`;
  $("#step-value").textContent = `${status.step || status.result?.steps || 0} / ${status.epoch || 0} of ${status.epochs || 0}`;
  $("#perplexity-value").textContent = status.perplexity ? Number(status.perplexity).toFixed(2) : "—";
  $("#tps-value").textContent = status.tokens_per_sec ? Number(status.tokens_per_sec).toFixed(1) : "—";
  $("#eta-value").textContent = status.eta_seconds ? formatDuration(status.eta_seconds) : "—";
  $("#lr-meter").textContent = status.learning_rate ? Number(status.learning_rate).toExponential(2) : "—";
  $("#progress-bar").style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0) * 100))}%`;
  $("#stop-button").disabled = !["STARTING", "TRAINING", "STOPPING"].includes(state);
  const exportState = String(status.export_state || "idle");
  const exportStatus = $("#gguf-export-status");
  $("#export-gguf-button").disabled = ["queued", "running"].includes(exportState);
  exportStatus.textContent = status.export_message || "Ready to export the active model and adapter.";
  exportStatus.className = `gguf-export-status ${exportState === "error" ? "error" : exportState === "completed" ? "completed" : ""}`;
  renderDiagnostics(status);
  if (status.dataset) renderDataset(status.dataset, status.dataset.previews?.[0]?.formatted);
  if (status.parameter_counts) updateParameterBadge(status.parameter_counts);
  if (status.nodes) viewState.nodes = status.nodes;
  if (status.activations) viewState.activations = status.activations;
  if (status.gradients) {
    viewState.gradients = status.gradients;
    renderGradientStream(status);
  }
  if (status.rubric_report) renderEvaluationReport(status.rubric_report);
  if (state === "EVALUATING") {
    $("#evaluate-rubric-button").disabled = true;
    $("#stop-evaluation-button").disabled = Boolean(status.evaluation_stopping);
    $("#stop-evaluation-button").textContent = status.evaluation_stopping ? "Stopping after current prompt…" : "Stop Evaluation";
    $("#rubric-state").textContent = status.evaluation_stopping
      ? "STOPPING"
      : `EVALUATING ${status.evaluation_step || 0}/${status.evaluation_total || 0}`;
    $("#rubric-state").className = "pill warn";
    $("#evaluation-progress-bar").style.width = `${100 * Number(status.evaluation_progress || 0)}%`;
  } else {
    $("#stop-evaluation-button").disabled = true;
    $("#stop-evaluation-button").textContent = "Stop Evaluation";
  }
  if (state === "ERROR") {
    $("#evaluate-rubric-button").disabled = false;
    $("#evaluate-rubric-button").textContent = "Run Base vs. LoRA Rubric";
    if (status.evaluation_adapter) {
      $("#rubric-state").textContent = "ERROR";
      $("#rubric-state").className = "pill error";
      $("#rubric-report-path").textContent = status.error || "Evaluation failed.";
    }
  }
  if (state === "ERROR" && status.error) toast(status.error, true);
}

/** Show whether the selected base model is actually loaded in the backend. */
function renderModelConnection(status) {
  const connection = status.model_connection || "disconnected";
  const badge = $("#model-connection-status");
  const labels = {
    connected: "CONNECTED",
    connecting: "CONNECTING",
    evaluating: "EVALUATING",
    error: "CONNECTION ERROR",
    disconnected: "NOT CONNECTED",
  };
  badge.textContent = labels[connection] || connection.toUpperCase();
  badge.className = `pill ${connection === "connected" ? "active" : ["connecting", "evaluating"].includes(connection) ? "warn" : connection === "error" ? "error" : "muted"}`;
  const details = [];
  if (status.connected_model) details.push(status.connected_model);
  if (status.model_device) details.push(status.model_device);
  if (status.model_precision) details.push(status.model_precision);
  if (status.model_connected_at) {
    details.push(`since ${new Date(status.model_connected_at * 1000).toLocaleTimeString()}`);
  }
  $("#connected-model-detail").textContent = status.model_error
    ? status.model_error
    : details.length
      ? details.join(" · ")
      : connection === "connecting"
        ? `Loading ${status.requested_model || status.connected_model || "selected model"}...`
        : "Choose a model folder, then connect it.";
  $("#connect-model-button").disabled = connection === "connecting";
}

/** Format remaining seconds for the telemetry summary. */
function formatDuration(seconds) {
  const amount = Math.max(0, Math.round(seconds));
  if (amount < 60) return `${amount}s`;
  return `${Math.floor(amount / 60)}m ${amount % 60}s`;
}

/**
 * Fill the "Diagnostic Readouts" strip from a metrics, validation, or status payload.
 * Field meanings are documented in LoRAEngine._diagnostic_fields (lora_engine.py).
 * Null or missing fields show "—". app.py clears them to null when a run starts.
 * The zero-gradient count turns amber whenever any LoRA projection had no gradient.
 */
function renderDiagnostics(status) {
  const num = (value) => (value == null || !Number.isFinite(Number(value)) ? null : Number(value));
  const bestPpl = num(status.best_val_ppl);
  $("#diag-best-ppl").textContent = bestPpl == null
    ? "—"
    : `${bestPpl.toFixed(2)} @ step ${status.best_val_step ?? "?"}`;
  const delta = num(status.overfit_delta);
  $("#diag-overfit-delta").textContent = delta == null ? "—" : `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`;
  const clipRate = num(status.clip_rate);
  const clipTotal = num(status.clip_steps_total);
  $("#diag-clip-rate").textContent = clipRate != null
    ? `${clipRate.toFixed(1)}% (${status.clipped_steps ?? 0}/${clipTotal ?? 0})`
    : num(status.step) ? "off" : "—";
  const zeroGrad = num(status.zero_grad_modules);
  const moduleCount = num(status.lora_module_count);
  const zeroGradEl = $("#diag-zero-grad");
  zeroGradEl.textContent = zeroGrad == null ? "—" : moduleCount ? `${zeroGrad}/${moduleCount}` : String(zeroGrad);
  zeroGradEl.style.color = zeroGrad ? "#fbbf24" : "";
  const tokenAcc = num(status.val_token_acc);
  $("#diag-token-acc").textContent = tokenAcc == null ? "—" : `${tokenAcc.toFixed(1)}%`;
}

/** Append a timestamped activity log entry and keep the latest messages visible. */
function appendLog(entry) {
  const log = $("#activity-log");
  const row = document.createElement("div");
  row.className = `log-entry ${entry.level === "error" ? "error" : ""}`;
  const time = document.createElement("span");
  time.className = "log-time";
  time.textContent = `[${entry.time || "now"}] `;
  row.append(time, document.createTextNode(entry.message || ""));
  log.append(row);
  while (log.children.length > 200) log.firstElementChild.remove();
  log.scrollTop = log.scrollHeight;
}

/** Render RAM and GPU memory meters. */
function renderSystem(system) {
  if (!system) return;
  $("#ram-meter").textContent = system.ram_percent == null ? "unavailable" : `${system.ram_used_gb} GB (${system.ram_percent}%)`;
  $("#vram-meter").textContent = system.gpu_allocated_gb == null ? "unavailable" : `${system.gpu_allocated_gb} / ${system.gpu_reserved_gb} GB`;
}

/** Refresh RAM and VRAM independently of training-step event frequency. */
async function pollTelemetry() {
  try {
    const result = await api("/api/telemetry");
    renderModelConnection(result.status || {});
    renderSystem(result.system);
  } catch (error) {
    if (!viewState.telemetryErrorShown) {
      viewState.telemetryErrorShown = true;
      toast(`Telemetry refresh failed: ${error.message}`, true);
    }
  }
}

/** Resize both drawing surfaces for their rendered dimensions and device scale. */
function resizeCanvases() {
  [canvas, chart, gradientChart].forEach((surface) => {
    const rect = surface.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    surface.width = Math.max(1, Math.floor(rect.width * ratio));
    surface.height = Math.max(1, Math.floor(rect.height * ratio));
    const context = surface.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
  });
  drawBoard();
  drawChart();
  drawGradientChart();
}

/** Draw the layered neural connectome, live signals, and clickable adapter nodes. */
function drawBoard() {
  const rect = canvas.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  if (!width || !height) return;
  board.clearRect(0, 0, width, height);
  const backdrop = board.createRadialGradient(
    width * 0.5,
    height * 0.46,
    8,
    width * 0.5,
    height * 0.46,
    Math.max(width, height) * 0.72,
  );
  backdrop.addColorStop(0, "#10233a");
  backdrop.addColorStop(0.52, "#091321");
  backdrop.addColorStop(1, "#050a13");
  board.fillStyle = backdrop;
  board.fillRect(0, 0, width, height);
  drawStarfield(width, height);

  viewState.hitTargets = [];
  board.save();
  board.translate(viewState.panX, viewState.panY);
  board.scale(viewState.zoom, viewState.zoom);
  const logicalWidth = width / viewState.zoom;
  const logicalHeight = height / viewState.zoom;
  const centerX = logicalWidth * 0.5;
  const centerY = logicalHeight * 0.46;
  const radiusX = logicalWidth * 0.405;
  const radiusY = logicalHeight * 0.39;
  const layerColors = ["#22d3ee", "#38bdf8", "#818cf8", "#e879f9", "#34d399"];
  const adapterLayers = new Set(
    viewState.nodes
      .filter((node) => node.kind === "lora")
      .map((node) => (node.name || "").match(/(?:layers|blocks|h)\.(\d+)(?:\.|$)/))
      .filter(Boolean)
      .map((match) => Number(match[1])),
  );
  const adapterIsActive = viewState.nodes.some((node) => node.kind === "lora");
  const adapterLayerIsActive = (layerIndex) =>
    adapterIsActive && (!adapterLayers.size || adapterLayers.has(layerIndex));
  const actualLayers = getLayerIndices();
  const layerCount = Math.min(5, actualLayers.length);
  const visibleLayers = Array.from({ length: layerCount }, (_, index) =>
    actualLayers[Math.round(index * (actualLayers.length - 1) / Math.max(layerCount - 1, 1))],
  );
  const activationFor = (layerIndex) => {
    const entry = Object.entries(viewState.activations).find(([name]) => {
      const match = name.match(/(?:layers|blocks|h)\.(\d+)(?:\.|$)/);
      return match && Number(match[1]) === layerIndex;
    });
    return Number(entry?.[1] || 0);
  };
  const activationMax = Math.max(
    1,
    ...visibleLayers.map((layerIndex) => activationFor(layerIndex)),
  );
  const activityProgress = viewState.pulse
    ? Math.min((performance.now() - viewState.activityStartedAt) / 2200, 1)
    : 1;
  const liveItems = viewState.activityItems.length && activityProgress < 1
    ? viewState.activityItems.map((item) => ({ ...item, progress: activityProgress }))
    : [];
  const columns = visibleLayers.map((layerIndex, columnIndex) => {
    const fraction = columnIndex / Math.max(layerCount - 1, 1);
    const normalizedX = -0.68 + fraction * 1.36;
    const x = centerX + normalizedX * radiusX;
    const verticalReach = radiusY * Math.sqrt(1 - normalizedX ** 2) * 0.82;
    const activation = Math.min(1, activationFor(layerIndex) / activationMax);
    const neuronCount = 7;
    const neurons = Array.from({ length: neuronCount }, (_, neuronIndex) => {
      const verticalPosition = (neuronIndex / (neuronCount - 1)) * 2 - 1;
      const depthShift = Math.sin((columnIndex + 1) * (neuronIndex + 2)) * 7;
      return {
        x: x + depthShift,
        y: centerY + verticalPosition * verticalReach,
        radius: 2.8 + activation * 1.8 + (neuronIndex % 3) * 0.45,
        kind: "layer",
        index: layerIndex,
        label: `L${layerIndex}`,
        activation,
      };
    });
    return { x, y: centerY, layerIndex, activation, neurons };
  });

  const glow = board.createRadialGradient(centerX, centerY, 2, centerX, centerY, radiusX);
  glow.addColorStop(0, "rgba(25, 77, 117, 0.23)");
  glow.addColorStop(0.62, "rgba(12, 46, 75, 0.09)");
  glow.addColorStop(1, "rgba(6, 18, 31, 0)");
  board.fillStyle = glow;
  board.beginPath();
  board.ellipse(centerX, centerY, radiusX, radiusY, 0, 0, Math.PI * 2);
  board.fill();

  [
    [centerX - radiusX * 0.52, "#22d3ee"],
    [centerX, "#a78bfa"],
    [centerX + radiusX * 0.52, "#34d399"],
  ].forEach(([x, color]) => {
    const halo = board.createRadialGradient(x, centerY, 1, x, centerY, radiusY * 0.8);
    halo.addColorStop(0, `${color}18`);
    halo.addColorStop(1, `${color}00`);
    board.fillStyle = halo;
    board.fillRect(x - radiusY, centerY - radiusY, radiusY * 2, radiusY * 2);
  });

  board.save();
  board.strokeStyle = "rgba(84, 177, 220, 0.18)";
  board.lineWidth = 1;
  board.beginPath();
  board.ellipse(centerX, centerY, radiusX, radiusY, 0, 0, Math.PI * 2);
  board.stroke();
  board.strokeStyle = "rgba(57, 151, 200, 0.10)";
  board.beginPath();
  board.ellipse(centerX, centerY, radiusX * 0.66, radiusY * 0.98, 0, 0, Math.PI * 2);
  board.stroke();
  board.beginPath();
  board.ellipse(centerX, centerY, radiusX * 0.32, radiusY * 0.94, 0, 0, Math.PI * 2);
  board.stroke();
  board.restore();

  for (let columnIndex = 0; columnIndex < columns.length - 1; columnIndex += 1) {
    const current = columns[columnIndex];
    const next = columns[columnIndex + 1];
    current.neurons.forEach((source, sourceIndex) => {
      next.neurons.forEach((target, targetIndex) => {
        const signal = (source.activation + next.activation) / 2;
        const alpha = 0.16 + signal * 0.24;
        drawNetworkCurve(
          source,
          target,
          layerColors[columnIndex % layerColors.length],
          0.8 + signal * 0.7,
          alpha,
          (sourceIndex - targetIndex) * 2.2,
          signal > 0.25,
        );
        const pulseRoute = (sourceIndex * 3 + targetIndex + columnIndex * 5) % 13 === 0;
        if (pulseRoute) {
          liveItems.forEach((item) => {
            const routeProgress = item.progress * (columns.length - 1);
            if (Math.floor(routeProgress) !== columnIndex) return;
            const progress = routeProgress - columnIndex;
            const pulseX = source.x + (target.x - source.x) * progress;
            const pulseY = source.y + (target.y - source.y) * progress;
            drawSignal(pulseX, pulseY, 1.8 + signal * 1.6, item.color);
          });
        }
      });
    });
  }

  columns.forEach((column, columnIndex) => {
    const color = layerColors[columnIndex % layerColors.length];
    const activeItems = liveItems.filter((item) =>
      Math.round(item.progress * (columns.length - 1)) === columnIndex,
    );
    column.neurons.forEach((neuron) => {
      drawNetworkNode(neuron, color, activeItems);
    });
    board.fillStyle = "rgba(193, 221, 241, 0.78)";
    board.font = "9px ui-monospace, Consolas, monospace";
    board.textAlign = "center";
    board.textBaseline = "middle";
    board.fillText(`L${column.layerIndex}`, column.x, centerY - radiusY * Math.sqrt(1 - ((column.x - centerX) / radiusX) ** 2) * 0.89);
  });

  const input = {
    x: Math.max(38, centerX - radiusX - 18),
    y: centerY,
    radius: 8,
    kind: "input",
    label: "INPUT",
  };
  const output = {
    x: Math.min(logicalWidth - 38, centerX + radiusX + 18),
    y: centerY,
    radius: 8,
    kind: "output",
    label: "OUTPUT",
  };
  columns[0].neurons.forEach((neuron, index) => {
    if (index % 2 === 0) drawNetworkCurve(input, neuron, "#19b8d5", 0.75, 0.24, (index - 3) * 8);
  });
  columns[columns.length - 1].neurons.forEach((neuron, index) => {
    if (index % 2 === 0) drawNetworkCurve(neuron, output, "#19b8d5", 0.75, 0.24, (index - 3) * 8);
  });
  drawNetworkNode(input, "#55e6ef");
  drawNetworkNode(output, "#55e6ef");
  board.fillStyle = "#9db8d0";
  board.font = "8px ui-monospace, Consolas, monospace";
  board.textAlign = "center";
  board.fillText("TOKEN INPUT", input.x, input.y + 20);
  board.fillText("MODEL OUTPUT", output.x, output.y + 20);

  const bypassColumns = [...new Set([0, Math.floor((layerCount - 1) / 2), layerCount - 2])]
    .filter((index) => index >= 0 && index < layerCount - 1);
  bypassColumns.forEach((columnIndex, bypassIndex) => {
    const source = columns[columnIndex].neurons[3];
    const target = columns[columnIndex + 1].neurons[3];
    const layerIndex = columns[columnIndex].layerIndex;
    const active = adapterLayerIsActive(layerIndex);
    const branchY = centerY + radiusY * 0.91;
    const span = target.x - source.x;
    const aNode = {
      x: source.x + span * 0.4,
      y: branchY,
      radius: 7,
      kind: "lora",
      index: layerIndex,
      part: "A",
      label: "A",
      active,
    };
    const bNode = {
      x: source.x + span * 0.6,
      y: branchY,
      radius: 7,
      kind: "lora",
      index: layerIndex,
      part: "B",
      label: "B",
      active,
    };
    const pathOpacity = active ? 0.82 : 0.2;
    const branchBend = 24 + bypassIndex * 3;
    drawNetworkCurve(source, aNode, "#fbbf24", active ? 2 : 1, pathOpacity, branchBend, active);
    drawNetworkCurve(aNode, bNode, "#c084fc", active ? 2.3 : 1, pathOpacity, 0, active);
    drawNetworkCurve(bNode, target, "#34d399", active ? 2 : 1, pathOpacity, branchBend, active);
    if (active) {
      const progress = (viewState.phase * 0.012 + bypassIndex * 0.31) % 1;
      [0, 0.5].forEach((offset) => {
        const routeProgress = (progress + offset) % 1;
        const segment = Math.floor(routeProgress * 3);
        const segmentProgress = (routeProgress * 3) % 1;
        const routes = [
          [source, aNode, branchBend, "#fbbf24"],
          [aNode, bNode, 0, "#c084fc"],
          [bNode, target, branchBend, "#34d399"],
        ];
        const [start, end, bend, color] = routes[segment];
        drawSignalOnCurve(
          start,
          end,
          bend,
          color,
          segmentProgress,
          2.2 + Math.sin(viewState.phase * 0.12 + offset) * 0.6,
        );
      });
    }
    drawNetworkNode(aNode, "#f59e0b");
    drawNetworkNode(bNode, "#34d399");
  });

  board.fillStyle = "rgba(153, 183, 208, 0.72)";
  board.textAlign = "left";
  board.font = "8px ui-monospace, Consolas, monospace";
  board.fillText("FROZEN BASE NETWORK", 14, 17);
  board.textAlign = "right";
  board.fillStyle = adapterIsActive ? "#d8b4fe" : "rgba(250, 190, 96, 0.72)";
  board.fillText(
    adapterIsActive ? "ADAPTER ACTIVE · A → B" : "ADAPTER STANDBY · LOAD OR TRAIN A RUN",
    logicalWidth - 14,
    17,
  );
  if (!viewState.nodes.length) {
    board.textAlign = "center";
    board.fillStyle = "rgba(179, 199, 218, 0.75)";
    board.fillText(
      "Live activation and A/B adapter flow appear when a trained adapter is loaded",
      centerX,
      logicalHeight * 0.91,
    );
  }
  board.restore();
}

/** Paint a deterministic star field behind the animated model network. */
function drawStarfield(width, height) {
  for (let index = 0; index < 110; index += 1) {
    const x = ((index * 0.61803398875) % 1) * width;
    const y = ((index * 0.7548776662) % 1) * height;
    const shimmer = 0.28 + 0.48 * ((Math.sin(viewState.phase * 0.035 + index) + 1) / 2);
    const radius = index % 11 === 0 ? 1.25 : 0.55 + (index % 3) * 0.18;
    board.beginPath();
    board.arc(x, y, radius, 0, Math.PI * 2);
    board.fillStyle = `rgba(157, 205, 235, ${shimmer})`;
    board.fill();
  }
}

/** Draw a softly glowing quadratic connection between two graph nodes. */
function drawNetworkCurve(start, end, color, lineWidth, alpha, bend = 0, glow = false) {
  board.beginPath();
  board.moveTo(start.x, start.y);
  board.quadraticCurveTo(
    (start.x + end.x) / 2,
    (start.y + end.y) / 2 + bend,
    end.x,
    end.y,
  );
  board.strokeStyle = color;
  board.globalAlpha = alpha;
  board.lineWidth = lineWidth;
  board.lineCap = "round";
  board.shadowColor = color;
  board.shadowBlur = glow ? 12 : 0;
  board.stroke();
  board.shadowBlur = 0;
  board.globalAlpha = 1;
}

/** Draw one glowing neuron or LoRA A/B node and register its hit region. */
function drawNetworkNode(node, color, activityItems = []) {
  const pulse = node.kind === "layer" && activityItems.length
    ? 0.82 + 0.18 * Math.sin(viewState.phase * 0.2 + node.index)
    : node.kind === "lora" && node.active
      ? 0.88 + 0.12 * Math.sin(viewState.phase * 0.18 + node.index)
      : 1;
  const radius = node.radius * pulse;
  board.beginPath();
  board.arc(node.x, node.y, radius * 2.5, 0, Math.PI * 2);
  board.fillStyle = color;
  board.globalAlpha = node.kind === "lora" ? (node.active ? 0.3 : 0.12) : 0.08 + (node.activation || 0) * 0.13;
  board.fill();
  board.globalAlpha = 1;
  board.beginPath();
  board.arc(node.x, node.y, radius, 0, Math.PI * 2);
  board.shadowColor = color;
  board.shadowBlur = node.kind === "lora" ? (node.active ? 18 : 7) : node.activation ? 10 : 4;
  board.fillStyle = node.kind === "lora" ? "#101626" : color;
  board.fill();
  board.lineWidth = node.kind === "lora" ? (node.active ? 2.2 : 1.3) : 0.8;
  board.strokeStyle = color;
  board.stroke();
  board.shadowBlur = 0;
  activityItems.forEach((item, index) => {
    board.beginPath();
    board.arc(node.x, node.y, radius * (1.7 + index * 0.42), 0, Math.PI * 2);
    board.strokeStyle = item.color;
    board.globalAlpha = 0.9;
    board.lineWidth = 1.2;
    board.shadowColor = item.color;
    board.shadowBlur = 8;
    board.stroke();
    board.shadowBlur = 0;
    board.globalAlpha = 1;
  });
  if (node.kind === "lora") {
    board.fillStyle = color;
    board.font = "bold 9px ui-monospace, Consolas, monospace";
    board.textAlign = "center";
    board.textBaseline = "middle";
    board.fillText(node.part, node.x, node.y + 0.5);
  }
  viewState.hitTargets.push({
    x: node.x - radius * 2.8,
    y: node.y - radius * 2.8,
    w: radius * 5.6,
    h: radius * 5.6,
    kind: node.kind,
    index: node.index,
    label: node.label,
    part: node.part,
  });
}

/** Add a passing activation pulse to a curved pathway. */
function drawSignal(x, y, radius, color) {
  board.beginPath();
  board.arc(x, y, radius, 0, Math.PI * 2);
  board.fillStyle = color;
  board.shadowColor = color;
  board.shadowBlur = 12;
  board.fill();
  board.shadowBlur = 0;
}

/** Place a traveling light along one curved adapter segment. */
function drawSignalOnCurve(start, end, bend, color, progress, radius) {
  const controlX = (start.x + end.x) / 2;
  const controlY = (start.y + end.y) / 2 + bend;
  const inverse = 1 - progress;
  const x = inverse ** 2 * start.x + 2 * inverse * progress * controlX + progress ** 2 * end.x;
  const y = inverse ** 2 * start.y + 2 * inverse * progress * controlY + progress ** 2 * end.y;
  drawSignal(x, y, radius, color);
}

/** Infer transformer layer indices from live adapter and activation module names. */
function getLayerIndices() {
  const names = [
    ...Object.keys(viewState.activations),
    ...viewState.nodes.map((node) => node.name || ""),
  ];
  const indices = new Set();
  names.forEach((name) => {
    const match = name.match(/(?:layers|blocks|h)\.(\d+)(?:\.|$)/);
    if (match) indices.add(Number(match[1]));
  });
  return indices.size ? [...indices].sort((a, b) => a - b) : [0, 1, 2, 3];
}

/** Animate live traces while pulse mode is enabled. */
function drawLoop() {
  if (viewState.pulse) {
    viewState.phase += 0.7;
    drawBoard();
  }
  viewState.animation = window.requestAnimationFrame(drawLoop);
}

/** Draw current train and validation loss series on the chart canvas. */
function drawChart() {
  const latestTrain = [...viewState.loss].reverse().find((point) => Number.isFinite(point.train));
  const latestValidation = [...viewState.loss].reverse().find((point) => Number.isFinite(point.validation));
  const describeLoss = (point, value) => {
    if (!point) return "—";
    const perplexity = Math.exp(Math.min(value, 20));
    return `${value.toFixed(2)} · PPL ${perplexity.toFixed(1)} @${point.step}`;
  };
  $("#loss-train-current").textContent = describeLoss(latestTrain, latestTrain?.train);
  $("#loss-validation-current").textContent = describeLoss(latestValidation, latestValidation?.validation);

  const rect = chart.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  if (!width || !height) return;
  chartContext.clearRect(0, 0, width, height);
  if (viewState.loss.length < 1) {
    chartContext.fillStyle = "#667b94";
    chartContext.font = "10px ui-sans-serif, system-ui";
    chartContext.fillText("Loss telemetry will appear after the first optimizer step.", 38, height / 2);
    return;
  }
  const points = viewState.loss.filter((point) => Number.isFinite(point.step));
  const values = points
    .flatMap((point) => [point.train, point.validation])
    .filter((value) => Number.isFinite(value));
  if (!values.length) return;
  const left = 43;
  const right = width - 9;
  const top = 9;
  const bottom = height - 23;
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const spread = rawMax - rawMin;
  const padding = spread > 0 ? spread * 0.08 : Math.max(Math.abs(rawMin) * 0.08, 0.05);
  const minValue = Math.max(0, rawMin - padding);
  const maxValue = rawMax + padding || minValue + 1;
  const decimals = Math.min(4, Math.max(2, Math.ceil(-Math.log10(maxValue - minValue)) + 1));
  const minStep = points[0].step;
  const maxStep = points[points.length - 1].step;
  const xAt = (step) => maxStep === minStep
    ? (left + right) / 2
    : left + (step - minStep) / (maxStep - minStep) * (right - left);
  const yAt = (value) => bottom - (value - minValue) / (maxValue - minValue) * (bottom - top);

  chartContext.font = "8px ui-monospace, Consolas, monospace";
  chartContext.textBaseline = "middle";
  chartContext.textAlign = "right";
  for (let tick = 0; tick <= 4; tick += 1) {
    const fraction = tick / 4;
    const y = top + fraction * (bottom - top);
    const value = maxValue - fraction * (maxValue - minValue);
    chartContext.strokeStyle = "rgba(110, 135, 160, 0.22)";
    chartContext.lineWidth = 1;
    chartContext.beginPath();
    chartContext.moveTo(left, y);
    chartContext.lineTo(right, y);
    chartContext.stroke();
    chartContext.fillStyle = "#91a1b7";
    chartContext.fillText(value.toFixed(decimals), left - 5, y);
  }
  chartContext.strokeStyle = "#52657b";
  chartContext.beginPath();
  chartContext.moveTo(left, top);
  chartContext.lineTo(left, bottom);
  chartContext.lineTo(right, bottom);
  chartContext.stroke();

  chartContext.textAlign = "center";
  chartContext.textBaseline = "top";
  for (let tick = 0; tick <= 4; tick += 1) {
    const fraction = tick / 4;
    const step = Math.round(minStep + fraction * (maxStep - minStep));
    const x = left + fraction * (right - left);
    chartContext.fillStyle = "#91a1b7";
    chartContext.fillText(String(step), x, bottom + 4);
  }

  [
    { key: "train", color: "#06b6d4" },
    { key: "validation", color: "#f59e0b" },
  ].forEach((series) => {
    const seriesPoints = points.filter((point) => Number.isFinite(point[series.key]));
    if (!seriesPoints.length) return;
    chartContext.beginPath();
    seriesPoints.forEach((point, index) => {
      const x = xAt(point.step);
      const y = yAt(point[series.key]);
      if (index === 0) chartContext.moveTo(x, y);
      else chartContext.lineTo(x, y);
    });
    chartContext.strokeStyle = series.color;
    chartContext.lineWidth = series.key === "validation" ? 2 : 1.8;
    chartContext.stroke();
    seriesPoints.forEach((point) => {
      chartContext.beginPath();
      chartContext.arc(xAt(point.step), yAt(point[series.key]), series.key === "validation" ? 2.8 : 1.8, 0, Math.PI * 2);
      chartContext.fillStyle = series.color;
      chartContext.fill();
    });
  });
}

/** Plot the rolling history of LoRA gradient L2 norms across optimizer steps. */
function drawGradientChart() {
  const rect = gradientChart.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  if (!width || !height) return;
  gradientChartContext.clearRect(0, 0, width, height);
  gradientChartContext.strokeStyle = "#26384d";
  gradientChartContext.lineWidth = 1;
  gradientChartContext.beginPath();
  gradientChartContext.moveTo(30, 7);
  gradientChartContext.lineTo(30, height - 15);
  gradientChartContext.lineTo(width - 6, height - 15);
  gradientChartContext.stroke();
  if (!viewState.gradHistory.length) {
    gradientChartContext.fillStyle = "#667b94";
    gradientChartContext.font = "10px ui-sans-serif, system-ui";
    gradientChartContext.fillText("Gradient norms stream on each optimizer step.", 38, height / 2);
    return;
  }
  const values = viewState.gradHistory
    .flatMap((point) => [point.total, point.lora_a, point.lora_b, point.raw])
    .filter(Number.isFinite);
  const maxValue = Math.max(...values, 1e-4);
  const xAt = (index) => 32 + index * (width - 42) / Math.max(viewState.gradHistory.length - 1, 1);
  const yAt = (value) => height - 17 - Math.max(0, value) / maxValue * (height - 26);
  [
    { key: "raw", color: "#f472b6", dashed: true },
    { key: "lora_a", color: "#06b6d4", dashed: false },
    { key: "lora_b", color: "#f59e0b", dashed: false },
    { key: "total", color: "#10b981", dashed: false },
  ].forEach((series) => {
    gradientChartContext.save();
    if (series.dashed) gradientChartContext.setLineDash([4, 3]);
    gradientChartContext.beginPath();
    let started = false;
    viewState.gradHistory.forEach((point, index) => {
      const val = point[series.key];
      if (!Number.isFinite(val)) return;
      const x = xAt(index);
      const y = yAt(val);
      if (!started) {
        gradientChartContext.moveTo(x, y);
        started = true;
      } else {
        gradientChartContext.lineTo(x, y);
      }
    });
    gradientChartContext.strokeStyle = series.color;
    gradientChartContext.lineWidth = series.key === "total" ? 1.8 : 1.3;
    gradientChartContext.stroke();
    gradientChartContext.restore();
  });
}

/** Format an individual LoRA parameter name into a compact layer label. */
function shortGradientName(name) {
  const layerMatch = name.match(/(?:layers|blocks|h)\.(\d+)\..*?(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).*?(lora_[AB])/);
  if (layerMatch) return `L${layerMatch[1]} · ${layerMatch[2]} · ${layerMatch[3]}`;
  return name.replace(/^base_model\.model\.model\./, "").replace(/\.weight$/, "");
}

/** Render live gradient summary scalars and the top active LoRA layer bars. */
function renderGradientStream(payload) {
  const gradients = payload?.gradients || viewState.gradients || {};
  const entries = Object.entries(gradients)
    .filter(([, value]) => Number.isFinite(Number(value)))
    .sort((a, b) => Number(b[1]) - Number(a[1]));
  const total = Number(payload?.grad_norm_total);
  const loraA = Number(payload?.grad_norm_a);
  const loraB = Number(payload?.grad_norm_b);
  const peak = Number(payload?.grad_norm_max ?? entries[0]?.[1]);
  const clipPill = $("#grad-clip-pill");
  if (Number.isFinite(total)) {
    $("#grad-total-value").textContent = total.toExponential(2);
    $("#grad-ab-value").textContent = `${Number.isFinite(loraA) ? loraA.toExponential(1) : "—"} / ${Number.isFinite(loraB) ? loraB.toExponential(1) : "—"}`;
    $("#grad-peak-value").textContent = Number.isFinite(peak) ? peak.toExponential(2) : "—";
    if (payload?.grad_clipped) {
      clipPill.textContent = "CLIPPED";
      clipPill.className = "pill warn";
    } else {
      clipPill.textContent = "STREAMING";
      clipPill.className = "pill active";
    }
  } else if (!entries.length) {
    $("#grad-total-value").textContent = "—";
    $("#grad-ab-value").textContent = "—";
    $("#grad-peak-value").textContent = "—";
    clipPill.textContent = "IDLE";
    clipPill.className = "pill muted";
  }

  const list = $("#gradient-stream-list");
  list.replaceChildren();
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "gradient-empty";
    empty.textContent = "Layer gradient norms will stream after the first optimizer step.";
    list.append(empty);
    return;
  }
  const top = entries.slice(0, 8);
  const maxNorm = Math.max(Number(top[0][1]), 1e-8);
  top.forEach(([name, norm]) => {
    const row = document.createElement("div");
    row.className = "gradient-row";
    const label = document.createElement("span");
    label.className = "gradient-name";
    label.title = name;
    label.textContent = shortGradientName(name);
    const track = document.createElement("div");
    track.className = "gradient-bar-track";
    const fill = document.createElement("div");
    fill.className = "gradient-bar-fill";
    fill.style.width = `${Math.max(4, Math.min(100, (Number(norm) / maxNorm) * 100))}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "gradient-val";
    value.textContent = Number(norm).toExponential(2);
    row.append(label, track, value);
    list.append(row);
  });
}

/** Show layer or adapter matrix details for the nearest clicked node. */
function inspectNode(node) {
  const inspector = $("#node-inspector");
  if (node.kind === "lora") {
    const candidates = viewState.nodes.filter((item) => item.kind === "lora");
    const detail = candidates.find((item) => {
      const match = (item.name || "").match(/(?:layers|blocks|h)\.(\d+)(?:\.|$)/);
      return match && Number(match[1]) === node.index;
    }) || candidates[Math.min(node.index, candidates.length - 1)];
    const shape = detail ? `${JSON.stringify(detail.a_shape)} / ${JSON.stringify(detail.b_shape)}` : "awaiting model load";
    const trainable = detail ? detail.trainable.toLocaleString() : "—";
    const gradient = detail ? detail.gradient_norm ?? 0 : 0;
    inspector.textContent = `LoRA ${node.part} · ${node.label} node | A/B shapes ${shape} | trainable weights ${trainable} | gradient norm ${Number(gradient).toExponential(2)}`;
    return;
  }
  if (node.kind === "layer") {
    const activationEntry = Object.entries(viewState.activations).find(([name]) => {
      const match = name.match(/(?:layers|blocks|h)\.(\d+)(?:\.|$)/);
      return match && Number(match[1]) === node.index;
    });
    const activation = activationEntry?.[1] ?? 0;
    inspector.textContent = `Frozen transformer block ${node.label} | activation norm ${Number(activation).toFixed(4)} | base weights frozen`;
    return;
  }
  inspector.textContent = node.kind === "input" ? "Token input bus · user prompt enters the model." : "Output head · next-token logits leave the model.";
}

/** Synchronize dock-button states with visible utility panels. */
function syncPopoutButtons() {
  POPOUT_MENUS.forEach(([buttonId, panelId]) => {
    const panel = document.getElementById(panelId);
    const button = document.getElementById(buttonId);
    button?.setAttribute("aria-expanded", String(Boolean(panel && !panel.hidden)));
  });
}

/** Close any open in-page utility panels when dismissing the transient popout. */
function closeTransientPopouts(returnFocus = false) {
  const activeMenuButton = viewState.activeMenuButton;
  document.querySelectorAll(".popout-panel").forEach((panel) => {
    panel.hidden = true;
  });
  const activePanel = activeMenuButton
    ? document.getElementById(activeMenuButton.getAttribute("aria-controls"))
    : null;
  viewState.activeMenuButton = activePanel && !activePanel.hidden ? activeMenuButton : null;
  syncPopoutButtons();
  if (returnFocus && activeMenuButton && viewState.activeMenuButton === null) {
    activeMenuButton.focus();
  }
}

/** Open a utility panel in its own movable browser window. */
function openDetachedPanel(panel) {
  if (panelWindow) {
    window.close();
    if (!window.closed) toast("Close this panel with the browser window controls.");
    return;
  }
  const existing = viewState.detachedWindows.get(panel.id);
  if (existing && !existing.closed) {
    existing.focus();
    return;
  }
  const sizes = {
    "control-rail": [540, 850],
    "validator-panel": [640, 520],
    "telemetry-panel": [560, 640],
    "generator-panel": [720, 820],
  };
  const [width, height] = sizes[panel.id] || [640, 600];
  const url = new URL(window.location.href);
  url.searchParams.set("panel", panel.id);
  const detached = window.open(
    url.href,
    `lorain-${panel.id}`,
    `width=${width},height=${height},resizable=yes,scrollbars=yes`,
  );
  if (!detached) {
    toast("The browser blocked the new window. Allow popups for this local app and try again.", true);
    return;
  }
  viewState.detachedWindows.set(panel.id, detached);
  closePopout(panel);
  toast("Opened this panel in a separate browser window.");
}

/** Close one panel or its separate browser window, then optionally restore focus. */
function closePopout(panel, returnFocus = false) {
  if (panelWindow) {
    window.close();
    if (!window.closed) toast("Close this panel with the browser window controls.");
    return;
  }
  panel.hidden = true;
  const menuEntry = POPOUT_MENUS.find(([, panelId]) => panelId === panel.id);
  const menuButton = menuEntry ? document.getElementById(menuEntry[0]) : null;
  if (viewState.activeMenuButton?.getAttribute("aria-controls") === panel.id) {
    viewState.activeMenuButton = null;
  }
  syncPopoutButtons();
  if (returnFocus) menuButton?.focus();
}

/** Toggle a utility panel in the main application window. */
function togglePopout(panelId, button, keyboardActivation = false) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  const detached = viewState.detachedWindows.get(panelId);
  if (detached && !detached.closed) {
    detached.focus();
    return;
  }
  viewState.detachedWindows.delete(panelId);
  const wasOpen = !panel.hidden;
  closeTransientPopouts();
  if (!wasOpen) {
    if (panelId === "generator-panel") refreshAdapters();
    panel.hidden = false;
    panel.style.zIndex = "20";
    button.setAttribute("aria-expanded", "true");
    viewState.activeMenuButton = button;
    window.requestAnimationFrame(() => {
      resizeCanvases();
      if (keyboardActivation) {
        panel.querySelector("input:not([disabled]), select:not([disabled]), button:not([disabled]):not(.popout-close)")?.focus();
      }
    });
  } else {
    viewState.activeMenuButton = null;
    syncPopoutButtons();
  }
}

/** Bind controls, popouts, connectome pan/zoom, and live parameter estimates. */
function bindControls() {
  $("#scan-button").addEventListener("click", () => scanFolders().catch((error) => toast(error.message, true)));
  $("#connect-model-button").addEventListener("click", () => connectModel());
  POPOUT_MENUS.forEach(([buttonId, panelId]) => {
    const button = document.getElementById(buttonId);
    button.addEventListener("click", (event) => {
      togglePopout(panelId, button, event.detail === 0);
    });
  });
  document.querySelectorAll(".popout-close").forEach((button) => {
    button.addEventListener("click", () => closePopout(button.closest(".popout-panel"), true));
  });
  document.querySelectorAll(".popout-window-button").forEach((button) => {
    button.addEventListener("click", () => openDetachedPanel(button.closest(".popout-panel")));
  });
  if (panelWindow) {
    const panel = document.getElementById(panelWindow);
    if (panel) {
      panel.hidden = false;
      const openButton = panel.querySelector(".popout-window-button");
      openButton.textContent = "Close Window";
      openButton.setAttribute("aria-label", "Close this separate panel window");
      openButton.title = "Close this separate browser window.";
      panel.querySelector(".popout-close").setAttribute("aria-label", "Close this window");
      const panelTitle = panel.querySelector("h2")?.textContent.trim();
      if (panelTitle) document.title = `${panelTitle} · LoRain Workbench`;
    }
  }
  document.addEventListener("pointerdown", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (panelWindow) return;
    if (target.closest(".workbench-dock")) return;
    const clickedPanel = target.closest(".popout-panel");
    if (clickedPanel) return;
    closeTransientPopouts();
  });
  document.addEventListener("keydown", (event) => {
    if (!panelWindow && event.key === "Escape" && document.querySelector(".popout-panel:not([hidden])")) {
      closeTransientPopouts(true);
    }
  });
  $("#validate-button").addEventListener("click", validateDataset);
  $("#start-button").addEventListener("click", startTraining);
  $("#stop-button").addEventListener("click", stopTraining);
  $("#merge-button").addEventListener("click", mergeAdapter);
  $("#export-gguf-button").addEventListener("click", exportGguf);
  $("#generate-button").addEventListener("click", generateComparison);
  $("#evaluate-rubric-button").addEventListener("click", runRubricEvaluation);
  $("#stop-evaluation-button").addEventListener("click", stopRubricEvaluation);
  $("#generator-adapter-refresh").addEventListener("click", () => refreshAdapters({ quiet: false }));
  $("#evaluation-adapter-refresh").addEventListener("click", () => refreshAdapters({ quiet: false }));
  $("#bypass-lora").addEventListener("change", updateGenerationModeUI);
  $("#generator-tab").addEventListener("click", () => {
    selectEvaluationTab("generator");
    refreshAdapters();
  });
  $("#rubric-tab").addEventListener("click", () => {
    selectEvaluationTab("rubric");
    refreshAdapters();
  });
  $("#resume-adapter").addEventListener("change", updateAdapterAvailability);
  $("#model-select").addEventListener("change", () => {
    $("#model-path").value = $("#model-select").value;
    updateEstimate();
  });
  $("#model-path").addEventListener("change", updateEstimate);
  ["rank", "alpha", "dropout"].forEach((id) => {
    $(`#${id}`).addEventListener("input", () => {
      $("#dropout-value").textContent = Number($("#dropout").value).toFixed(2);
      updateParameterBadge();
    });
  });
  document.querySelectorAll('input[name="target"]').forEach((input) => {
    input.addEventListener("change", () => {
      updateEstimate();
      updateParameterBadge();
    });
  });
  $("#adapter-strength").addEventListener("input", () => {
    $("#strength-value").textContent = effectiveStrength().toFixed(2);
  });
  $("#merge-strength").addEventListener("input", () => {
    $("#merge-strength-value").textContent = Number($("#merge-strength").value).toFixed(2);
  });
  $("#pulse-toggle").addEventListener("click", () => {
    viewState.pulse = !viewState.pulse;
    $("#pulse-toggle").classList.toggle("active", viewState.pulse);
    drawBoard();
  });
  $("#zoom-in").addEventListener("click", () => {
    viewState.zoom = Math.min(2.2, viewState.zoom + 0.12);
    drawBoard();
  });
  $("#zoom-out").addEventListener("click", () => {
    viewState.zoom = Math.max(0.65, viewState.zoom - 0.12);
    drawBoard();
  });
  $("#compare-mode").addEventListener("change", updateGenerationModeUI);
  updateGenerationModeUI();
  canvas.addEventListener("pointerdown", (event) => {
    viewState.dragging = true;
    viewState.pointer = { x: event.clientX, y: event.clientY, moved: false };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!viewState.dragging || !viewState.pointer) return;
    const dx = event.clientX - viewState.pointer.x;
    const dy = event.clientY - viewState.pointer.y;
    if (Math.abs(dx) + Math.abs(dy) > 2) viewState.pointer.moved = true;
    viewState.panX += dx;
    viewState.panY += dy;
    viewState.pointer = { ...viewState.pointer, x: event.clientX, y: event.clientY };
    drawBoard();
  });
  canvas.addEventListener("pointerup", (event) => {
    viewState.dragging = false;
    canvas.releasePointerCapture(event.pointerId);
    if (!viewState.pointer?.moved) {
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left - viewState.panX) / viewState.zoom;
      const y = (event.clientY - rect.top - viewState.panY) / viewState.zoom;
      const node = (viewState.hitTargets || []).slice().reverse().find((item) =>
        x >= item.x && x <= item.x + item.w && y >= item.y && y <= item.y + item.h,
      );
      if (node) inspectNode(node);
    }
    viewState.pointer = null;
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    viewState.zoom = Math.max(0.65, Math.min(2.2, viewState.zoom + (event.deltaY < 0 ? 0.06 : -0.06)));
    drawBoard();
  }, { passive: false });
}

/** Switch the generator panel between interactive A/B and rubric evaluation. */
function selectEvaluationTab(name) {
  const showRubric = name === "rubric";
  $("#generator-tab-content").hidden = showRubric;
  $("#rubric-tab-content").hidden = !showRubric;
  $("#generator-tab").classList.toggle("active", !showRubric);
  $("#rubric-tab").classList.toggle("active", showRubric);
  $("#generator-tab").setAttribute("aria-selected", String(!showRubric));
  $("#rubric-tab").setAttribute("aria-selected", String(showRubric));
}

bindControls();
initialize();
