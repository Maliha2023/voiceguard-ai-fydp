const VIEW_META = {
  analyzer: {
    title: "Audio Deepfake Analyzer",
    subtitle: "Real-time synthetic speech detection via 40-MFCC & Mel-Spectrogram features",
    cta: "Upload Audio",
  },
  comparison: {
    title: "Model Benchmark & Evaluation",
    subtitle: "Baseline 2D CNN vs. Hybrid CNN-LSTM on ASVspoof 2019 Logical Access",
    cta: "Upload Audio",
  },
  batch: {
    title: "Batch Queue & Dataset Explorer",
    subtitle: "ASVspoof 2019 LA · audiomentations Pipeline & Recent Inference Logs",
    cta: "Run Batch Scan",
  },
  pipeline: {
    title: "Hybrid CNN-LSTM Pipeline",
    subtitle: "Exact model architecture and feature preprocessing from Phase-1/thesis.ipynb",
    cta: "Upload Audio",
  },
  export: {
    title: "Export Reports & Slides",
    subtitle: "Download Title, Phase-I, Phase-II deliverables, session JSON, and batch CSV",
    cta: "Upload Audio",
  },
};

const state = {
  theme: "dark",
  view: "analyzer",
  model: "hybrid",
  featureType: "mel",
  activeSampleId: "spoof_demo",
  uploadedFile: null,
  lastAudioUrl: null,
  isRecording: false,
  recStopFn: null,
  lastResult: null,
  healthData: null,
  benchmarksData: null,
  batchRows: [],
};

const els = {
  layout: document.getElementById("dashboard-layout"),
  sidebarBackdrop: document.getElementById("sidebar-backdrop"),
  btnToggleSidebar: document.getElementById("btn-toggle-sidebar"),
  btnCloseSidebar: document.getElementById("btn-close-sidebar"),
  sideLinks: document.querySelectorAll(".side-link"),
  views: {
    analyzer: document.getElementById("view-analyzer"),
    comparison: document.getElementById("view-comparison"),
    batch: document.getElementById("view-batch"),
    pipeline: document.getElementById("view-pipeline"),
    export: document.getElementById("view-export"),
  },
  pageTitle: document.getElementById("page-title"),
  pageSubtitle: document.getElementById("page-subtitle"),
  modelSelect: document.getElementById("model-select"),
  sidebarModelName: document.getElementById("sidebar-model-name"),
  sidebarModePill: document.getElementById("sidebar-mode-pill"),
  btnLight: document.getElementById("btn-light"),
  btnDark: document.getElementById("btn-dark"),
  iconSun: document.getElementById("icon-sun"),
  iconMoon: document.getElementById("icon-moon"),
  btnHeaderCta: document.getElementById("btn-header-cta"),
  ctaLabel: document.getElementById("cta-label"),
  btnHeaderMic: document.getElementById("btn-header-mic"),
  headerMicLabel: document.getElementById("header-mic-label"),
  btnHeaderSys: document.getElementById("btn-header-sys"),
  headerSysLabel: document.getElementById("header-sys-label"),
  backendBadge: document.getElementById("backend-badge"),
  backendNotice: document.getElementById("backend-notice"),
  sampleChips: document.querySelectorAll(".sample-chip"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("audio-file-input"),
  btnRecordMic: document.getElementById("btn-record-mic"),
  micBtnLabel: document.getElementById("mic-btn-label"),
  btnRecordSystem: document.getElementById("btn-record-system"),
  sysBtnLabel: document.getElementById("sys-btn-label"),
  btnUpload: document.getElementById("btn-upload"),
  audioPlayer: document.getElementById("audio-player"),
  audioFilename: document.getElementById("audio-filename"),
  audioMeta: document.getElementById("audio-meta"),
  waveformBox: document.getElementById("waveform-box"),
  verdictBadge: document.getElementById("verdict-badge"),
  verdictDot: document.getElementById("verdict-dot"),
  verdictBadgeText: document.getElementById("verdict-badge-text"),
  scoreBox: document.getElementById("score-box"),
  scoreLabel: document.getElementById("score-label"),
  scoreValue: document.getElementById("score-value"),
  scoreTelemetry: document.getElementById("score-telemetry"),
  bonafideProbVal: document.getElementById("bonafide-prob-val"),
  spoofProbVal: document.getElementById("spoof-prob-val"),
  bonafideSplitBar: document.getElementById("bonafide-split-bar"),
  spoofSplitBar: document.getElementById("spoof-split-bar"),
  latencyValue: document.getElementById("latency-value"),
  baselineValue: document.getElementById("baseline-value"),
  inferenceTag: document.getElementById("inference-tag"),
  featBtns: document.querySelectorAll(".feat-btn"),
  spectrogramGrid: document.getElementById("spectrogram-grid"),
  specCaption: document.getElementById("spec-caption"),
  pipelineStrip: document.getElementById("pipeline-strip"),
  filterPills: document.querySelectorAll(".filter-pill"),
  comparisonKpiRow: document.getElementById("comparison-kpi-row"),
  accuracyChart: document.getElementById("accuracy-chart"),
  experimentsTbody: document.getElementById("experiments-tbody"),
  batchFileInput: document.getElementById("batch-file-input"),
  btnBatchUpload: document.getElementById("btn-batch-upload"),
  btnBatchReset: document.getElementById("btn-batch-reset"),
  batchTbody: document.getElementById("batch-tbody"),
  archStagesGrid: document.getElementById("arch-stages-grid"),
  healthJson: document.getElementById("health-json"),
  deliverablesGrid: document.getElementById("deliverables-grid"),
  btnExportJson: document.getElementById("btn-export-json"),
  btnExportCsv: document.getElementById("btn-export-csv"),
};

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  const isLight = theme === "light";

  els.btnLight.classList.toggle("active", isLight);
  els.btnDark.classList.toggle("active", !isLight);
  els.btnLight.setAttribute("aria-pressed", String(isLight));
  els.btnDark.setAttribute("aria-pressed", String(!isLight));

  els.iconSun.src = isLight ? "assets/icons/sun-white.svg" : "assets/icons/sun-muted.svg";
  els.iconMoon.src = isLight ? "assets/icons/moon-muted.svg" : "assets/icons/moon-white.svg";

  if (state.lastResult && state.lastResult.verdict === "SPOOF") {
    els.verdictDot.src = isLight ? "assets/icons/dot-spoof-light.svg" : "assets/icons/dot-spoof-dark.svg";
  }
}

function isMobileViewport() {
  return window.innerWidth <= 1024;
}

function setMobileDrawer(open) {
  els.layout.classList.toggle("drawer-open", open);
  if (els.sidebarBackdrop) {
    els.sidebarBackdrop.classList.toggle("visible", open);
    els.sidebarBackdrop.setAttribute("aria-hidden", String(!open));
  }
}

function toggleSidebarMenu() {
  if (isMobileViewport()) {
    setMobileDrawer(!els.layout.classList.contains("drawer-open"));
  } else {
    els.layout.classList.toggle("sidebar-collapsed");
  }
}

function setView(viewName) {
  state.view = viewName;
  const meta = VIEW_META[viewName] || VIEW_META.analyzer;
  els.pageTitle.textContent = meta.title;
  els.pageSubtitle.textContent = meta.subtitle;
  els.ctaLabel.textContent = meta.cta;

  els.sideLinks.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  Object.entries(els.views).forEach(([k, el]) => {
    el.classList.toggle("active", k === viewName);
  });

  if (isMobileViewport()) {
    setMobileDrawer(false);
  }
}

function renderWaveform(bars, anomalyRange) {
  els.waveformBox.innerHTML = "";
  bars.forEach((h, idx) => {
    const bar = document.createElement("div");
    const isAnomaly = Array.isArray(anomalyRange) && idx >= anomalyRange[0] && idx <= anomalyRange[1];
    bar.className = isAnomaly ? "wave-bar anomaly" : "wave-bar";
    bar.style.height = `${h}px`;
    els.waveformBox.appendChild(bar);
  });
}

function renderSpectrogram(grid) {
  els.spectrogramGrid.innerHTML = "";
  grid.forEach((rowVals) => {
    const rowEl = document.createElement("div");
    rowEl.className = "spec-row";
    rowVals.forEach((lvl) => {
      const cell = document.createElement("div");
      cell.className = `spec-cell lvl-${lvl}`;
      rowEl.appendChild(cell);
    });
    els.spectrogramGrid.appendChild(rowEl);
  });
}

function renderAnalysisResult(res) {
  state.lastResult = res;
  const isSpoof = res.verdict === "SPOOF";
  const isLight = state.theme === "light";

  els.audioFilename.textContent = res.filename;
  const khz = res.sample_rate ? `${(res.sample_rate / 1000).toFixed(0)} kHz` : "16 kHz";
  els.audioMeta.textContent = `${khz} · Mono · ${res.duration_sec}s · 200 Frames · ${res.model_name}`;

  if (res.audio_url) {
    els.audioPlayer.src = res.audio_url;
  }

  els.verdictBadge.className = `badge-pill ${isSpoof ? "badge-spoof" : "badge-bonafide"}`;
  els.verdictBadgeText.textContent = isSpoof ? "SYNTHETIC / SPOOF" : "BONAFIDE / HUMAN";
  if (isSpoof) {
    els.verdictDot.style.display = "inline-block";
    els.verdictDot.src = isLight ? "assets/icons/dot-spoof-light.svg" : "assets/icons/dot-spoof-dark.svg";
  } else {
    els.verdictDot.style.display = "none";
  }

  els.scoreBox.className = `score-panel ${isSpoof ? "score-spoof" : "score-bonafide"}`;
  els.scoreLabel.textContent = isSpoof ? "Spoof Confidence Score" : "Human Confidence Score";
  const spoofPct = Number(res.spoof_probability ?? 0);
  const bonafidePct =
    res.bonafide_probability !== undefined && res.bonafide_probability !== null
      ? Number(res.bonafide_probability)
      : Math.max(0, 100 - spoofPct);
  const displayPct = (isSpoof ? spoofPct : bonafidePct).toFixed(1);
  els.scoreValue.textContent = `${displayPct}%`;
  els.scoreTelemetry.textContent = `Sigmoid Output: ${res.sigmoid} · Bonafide ${bonafidePct.toFixed(1)}% vs Spoof ${spoofPct.toFixed(1)}%`;

  if (els.bonafideProbVal) els.bonafideProbVal.textContent = `${bonafidePct.toFixed(1)}%`;
  if (els.spoofProbVal) els.spoofProbVal.textContent = `${spoofPct.toFixed(1)}%`;
  if (els.bonafideSplitBar) els.bonafideSplitBar.style.width = `${Math.max(0, Math.min(100, bonafidePct))}%`;
  if (els.spoofSplitBar) els.spoofSplitBar.style.width = `${Math.max(0, Math.min(100, spoofPct))}%`;

  els.latencyValue.textContent = `${res.latency_ms} ms`;
  els.baselineValue.textContent =
    res.baseline_score !== null && res.baseline_score !== undefined
      ? `${(100 - Number(res.baseline_score)).toFixed(1)}% Bonafide · ${Number(res.baseline_score).toFixed(1)}% Spoof`
      : "Not Loaded";

  els.inferenceTag.textContent =
    res.inference_mode === "live_keras_model"
      ? "Mode: Live Keras Model (backend/models/)"
      : "Mode: Demo Simulated Score (spectral heuristic; load .keras weights for ML verdict)";

  if (res.mode_notice) {
    els.backendNotice.textContent = res.mode_notice;
  }

  els.specCaption.textContent =
    res.feature_type === "mfcc"
      ? "40-coefficient MFCC cepstral cues extracted across 200 padded/truncated acoustic frames."
      : "Highlighted high-energy bands show spectral/vocoder cues across 200 acoustic frames.";

  renderWaveform(res.waveform_bars || [], res.anomaly_range);
  renderSpectrogram(res.spectrogram_grid || []);
}

function renderPipelineStages(container, stages) {
  container.innerHTML = stages
    .map(
      (st) => `
      <article class="kpi-card">
        <span class="kpi-title">${st.step}</span>
        <span class="kpi-value" style="font-size:17px;">${st.shape}</span>
        <span class="kpi-delta planned" style="font-family:'JetBrains Mono',monospace;font-size:11px;">${st.code}</span>
      </article>`
    )
    .join("");
}

function renderComparisonView(scope = "all") {
  const data = state.benchmarksData;
  if (!data) return;

  const cards =
    scope === "10k"
      ? [
          { title: "Hybrid CNN-LSTM (10k+10k)", value: "99.23%", delta: "Loss 0.0232 · EarlyStopping", status: "verified" },
          { title: "Balanced Training Pool", value: "20,000", delta: "10k Bonafide + 10k Spoof", status: "verified" },
          { title: "Stratified Split", value: "70/15/15", delta: "Train / Val / Test", status: "verified" },
          { title: "Equal Error Rate (EER)", value: "Phase-II", delta: "Scheduled LA Eval & FoR", status: "planned" },
        ]
      : scope === "1k"
      ? [
          { title: "Baseline 2D CNN (1k+1k)", value: "94.00%", delta: "10 Epochs · Loss 0.2662", status: "verified" },
          { title: "Hybrid CNN-LSTM (1k+1k)", value: "92.67%", delta: "10 Epochs · Loss 0.2542", status: "verified" },
          { title: "Hybrid Regularized (30 ep)", value: "91.33%", delta: "Conv/LSTM/Dense Dropout", status: "verified" },
          { title: "Equal Error Rate (EER)", value: "Phase-II", delta: "Scheduled LA Eval & FoR", status: "planned" },
        ]
      : [
          { title: "Final Hybrid (10k+10k)", value: "99.23%", delta: "Verified in thesis.ipynb · Loss 0.0232", status: "verified" },
          { title: "Baseline 2D CNN (1k+1k)", value: "94.00%", delta: "Spatial Conv2D · Loss 0.2662", status: "verified" },
          { title: "Hybrid CNN-LSTM (1k+1k)", value: "92.67%", delta: "Conv2D + LSTM(64) · Loss 0.2542", status: "verified" },
          { title: "Equal Error Rate (EER)", value: "Phase-II", delta: "Scheduled (LA Eval · FoR · 2021)", status: "planned" },
        ];

  els.comparisonKpiRow.innerHTML = cards
    .map(
      (c) => `
      <article class="kpi-card">
        <span class="kpi-title">${c.title}</span>
        <span class="kpi-value">${c.value}</span>
        <span class="kpi-delta ${c.status === "planned" ? "planned" : ""}">${c.delta}</span>
      </article>`
    )
    .join("");

  const filtered =
    scope === "all"
      ? data.experiments
      : data.experiments.filter((e) => (scope === "10k" ? e.dataset.includes("10k") : e.dataset.includes("1k")));

  els.experimentsTbody.innerHTML = filtered
    .map(
      (row) => `
      <tr>
        <td><strong>${row.model}</strong></td>
        <td>${row.dataset}</td>
        <td>${row.epochs}</td>
        <td>${row.regularization}</td>
        <td><strong>${row.test_accuracy}</strong></td>
        <td><code>${row.test_loss}</code></td>
        <td><code>${row.source}</code></td>
      </tr>`
    )
    .join("");

  const chartItems = [
    { label: "CNN 1k (10ep)", val: 94.0, cyan: true },
    { label: "Hybrid 1k (10ep)", val: 92.67, cyan: false },
    { label: "Hybrid 1k (30ep)", val: 92.0, cyan: false },
    { label: "Hybrid Reg", val: 91.33, cyan: false },
    { label: "Hybrid 10k+10k", val: 99.23, cyan: true },
  ];
  els.accuracyChart.innerHTML = chartItems
    .map((item) => {
      const h = Math.round(((item.val - 85) / 16) * 135 + 25);
      return `
        <div class="chart-col">
          <span class="chart-val">${item.val.toFixed(2)}%</span>
          <div class="chart-bar ${item.cyan ? "cyan" : ""}" style="height:${h}px;"></div>
          <span class="chart-lbl">${item.label}</span>
        </div>`;
    })
    .join("");
}

function renderBatchRows(rows) {
  state.batchRows = rows;
  els.batchTbody.innerHTML = rows
    .map((r) => {
      const isSpoof = r.verdict === "SPOOF";
      const badgeCls = isSpoof ? "badge-spoof" : r.verdict === "BONAFIDE" ? "badge-bonafide" : "badge-sim";
      return `
        <tr>
          <td><code>${r.filename}</code></td>
          <td>${r.source}</td>
          <td>${r.duration_sec}s</td>
          <td><strong>${r.confidence}%</strong></td>
          <td><span class="badge-pill ${badgeCls}">${r.verdict}</span></td>
        </tr>`;
    })
    .join("");
}

async function loadHealth() {
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    state.healthData = data;
    const isLive = data.inference_mode === "live_keras_model";
    els.backendBadge.className = `mode-pill ${isLive ? "mode-live" : "mode-sim"}`;
    els.backendBadge.textContent = isLive ? "Live Keras Model" : "Demo Simulation Mode";
    els.sidebarModePill.className = `badge-pill ${isLive ? "badge-bonafide" : "badge-sim"}`;
    els.sidebarModePill.textContent = isLive ? "Live Keras Active" : "Demo Simulation";
    els.backendNotice.textContent = data.notice;
    els.healthJson.textContent = JSON.stringify(data, null, 2);
  } catch {
    els.backendBadge.textContent = "Backend Offline";
    els.sidebarModePill.textContent = "Server Offline";
    els.backendNotice.textContent = "Start server: python backend/app.py";
  }
}

async function loadBenchmarks() {
  const resp = await fetch("/api/benchmarks");
  const data = await resp.json();
  state.benchmarksData = data;
  renderPipelineStages(els.pipelineStrip, data.architecture_stages);
  renderPipelineStages(els.archStagesGrid, data.architecture_stages);
  renderComparisonView("all");
}

async function loadBatchPresets() {
  const resp = await fetch("/api/batch-presets");
  const data = await resp.json();
  renderBatchRows(data.rows || []);
}

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderDeliverables(phases) {
  if (!els.deliverablesGrid) return;
  if (!Array.isArray(phases) || phases.length === 0) {
    els.deliverablesGrid.innerHTML = `
      <article class="surface-card phase-export-card">
        <h2 class="card-title">FYDP Deliverables Unavailable</h2>
        <p class="card-sub">Could not load deliverables catalog from /api/deliverables.</p>
      </article>`;
    return;
  }

  els.deliverablesGrid.innerHTML = phases
    .map((phase) => {
      const items = Array.isArray(phase.items) ? phase.items : [];
      const hasItems = items.length > 0;
      const badgeText = hasItems ? `${items.length} file${items.length > 1 ? "s" : ""}` : "Folder empty";
      const itemsHtml = hasItems
        ? `<div class="deliverable-list">
            ${items
              .map(
                (item) => `
                <div class="deliverable-item">
                  <div class="deliverable-meta">
                    <span class="deliverable-title">${escapeHtml(item.title)}</span>
                    <span class="deliverable-sub">${escapeHtml(item.tag)}${item.size ? ` · ${escapeHtml(item.size)}` : ""}</span>
                  </div>
                  <a class="btn-primary btn-compact deliverable-btn" href="${escapeHtml(item.url)}" download>Download</a>
                </div>`
              )
              .join("")}
          </div>`
        : `<div class="phase-empty-note">${escapeHtml(
            phase.empty_note || `No files found inside ${phase.folder || "this folder"} yet.`
          )}</div>`;

      return `
        <article class="surface-card phase-export-card" data-phase="${escapeHtml(phase.phase_id)}">
          <div class="phase-card-head">
            <div>
              <h2 class="card-title">${escapeHtml(phase.phase_name)}</h2>
              <p class="card-sub">${escapeHtml(phase.description)}</p>
            </div>
            <span class="phase-badge ${hasItems ? "" : "empty"}">${badgeText}</span>
          </div>
          ${itemsHtml}
        </article>`;
    })
    .join("");
}

async function loadDeliverables() {
  if (!els.deliverablesGrid) return;
  try {
    const resp = await fetch("/api/deliverables");
    const data = await resp.json();
    if (resp.ok && data.phases) {
      renderDeliverables(data.phases);
    } else {
      renderDeliverables([]);
    }
  } catch {
    renderDeliverables([]);
  }
}

async function analyzeSample(sampleId) {
  state.uploadedFile = null;
  state.activeSampleId = sampleId;
  els.sampleChips.forEach((c) => c.classList.toggle("active", c.dataset.sample === sampleId));
  const resp = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sample_id: sampleId, feature_type: state.featureType, model: state.model }),
  });
  const data = await resp.json();
  if (resp.ok) renderAnalysisResult(data);
}

async function audioBufferToMonoWavFile(audioBuffer, wavFilename, normalizeIfQuiet = false) {
  const nFrames = audioBuffer.length;
  const nCh = audioBuffer.numberOfChannels || 1;
  const mono = new Float32Array(nFrames);
  for (let ch = 0; ch < nCh; ch += 1) {
    const chData = audioBuffer.getChannelData(ch);
    for (let i = 0; i < nFrames; i += 1) mono[i] += chData[i] / nCh;
  }
  const pcm16k = downsampleFloat32(mono, audioBuffer.sampleRate, 16000);
  let peak = 0;
  for (let i = 0; i < pcm16k.length; i += 1) {
    const a = Math.abs(pcm16k[i]);
    if (a > peak) peak = a;
  }
  if (normalizeIfQuiet && peak >= 0.0012 && peak < 0.35) {
    const gain = Math.min(12.0, 0.78 / peak);
    for (let i = 0; i < pcm16k.length; i += 1) {
      pcm16k[i] = Math.max(-0.98, Math.min(0.98, pcm16k[i] * gain));
    }
  }
  const wavBlob = encodeMonoWav(pcm16k, 16000);
  const file = new File([wavBlob], wavFilename, { type: "audio/wav" });
  return { file, peak, durationSec: pcm16k.length / 16000 };
}

async function prepareAudioForBackend(file) {
  const lower = (file.name || "").toLowerCase();
  if (lower.endsWith(".wav") || lower.endsWith(".flac")) {
    return file;
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return file;
  const ctx = new AudioCtx();
  try {
    const rawBuf = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(rawBuf);
    const baseName = file.name.replace(/\.[^.]+$/, "") || "uploaded_audio";
    const { file: wavFile } = await audioBufferToMonoWavFile(decoded, `${baseName}.wav`, false);
    return wavFile;
  } finally {
    if (ctx.state !== "closed") ctx.close().catch(() => {});
  }
}

async function analyzeUploadedFile(file) {
  state.uploadedFile = file;
  els.sampleChips.forEach((c) => c.classList.remove("active"));
  els.btnUpload.disabled = true;
  try {
    let uploadFile = file;
    try {
      uploadFile = await prepareAudioForBackend(file);
    } catch (convErr) {
      els.backendNotice.textContent = `Could not decode audio format in browser: ${convErr.message || convErr}`;
      return;
    }
    state.uploadedFile = uploadFile;

    const form = new FormData();
    form.append("audio", uploadFile);
    form.append("feature_type", state.featureType);
    form.append("model", state.model);

    if (uploadFile.name.toLowerCase().endsWith(".wav")) {
      if (state.lastAudioUrl) URL.revokeObjectURL(state.lastAudioUrl);
      state.lastAudioUrl = URL.createObjectURL(uploadFile);
      els.audioPlayer.src = state.lastAudioUrl;
      els.audioPlayer.load();
    } else {
      els.audioPlayer.removeAttribute("src");
    }

    const resp = await fetch("/api/analyze", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      els.backendNotice.textContent = data.error || "Failed to analyze audio.";
      return;
    }
    renderAnalysisResult(data);
  } finally {
    els.btnUpload.disabled = false;
  }
}

function downsampleFloat32(samples, inputRate, targetRate = 16000) {
  if (!samples || !samples.length || inputRate === targetRate) return samples;
  const ratio = inputRate / targetRate;
  const outLength = Math.max(1, Math.round(samples.length / ratio));
  const result = new Float32Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] || 0;
    const s1 = samples[Math.min(idx + 1, samples.length - 1)] || 0;
    result[i] = s0 + (s1 - s0) * frac;
  }
  return result;
}

function encodeMonoWav(floatSamples, sampleRate = 16000) {
  const buffer = new ArrayBuffer(44 + floatSamples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + floatSamples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, floatSamples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < floatSamples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function formatTimer(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function syncRecordControls({ mode = null, active = false, timerText = null } = {}) {
  const micPairs = [
    { btn: els.btnRecordMic, labelEl: els.micBtnLabel, idle: "Record Mic", stopPrefix: "Stop & Analyze" },
    { btn: els.btnHeaderMic, labelEl: els.headerMicLabel, idle: "Record Mic", stopPrefix: "Stop" },
  ];
  const sysPairs = [
    { btn: els.btnRecordSystem, labelEl: els.sysBtnLabel, idle: "Tab / Device Audio", stopPrefix: "Stop & Analyze" },
    { btn: els.btnHeaderSys, labelEl: els.headerSysLabel, idle: "Tab Audio", stopPrefix: "Stop" },
  ];
  const allPairs = [...micPairs, ...sysPairs];
  const activeSet = mode === "system" ? sysPairs : mode === "mic" ? micPairs : [];

  allPairs.forEach(({ btn, labelEl, idle, stopPrefix }) => {
    if (!btn) return;
    const isMatch = active && activeSet.some((item) => item.btn === btn);
    btn.classList.toggle("recording", isMatch);
    btn.setAttribute("aria-pressed", String(isMatch));
    btn.disabled = active ? !isMatch : false;
    if (labelEl) {
      labelEl.textContent = isMatch && timerText ? `${stopPrefix} (${timerText})` : idle;
    }
  });

  if (els.btnUpload) els.btnUpload.disabled = active;
  if (els.btnHeaderCta) els.btnHeaderCta.disabled = active;
}

async function acquireRawMicStream() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Microphone API is blocked here. Open http://127.0.0.1:5000 in Chrome or Edge.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    if (err && (err.name === "OverconstrainedError" || err.name === "ConstraintNotSatisfiedError")) {
      return await navigator.mediaDevices.getUserMedia({ audio: true });
    }
    throw err;
  }
}

async function acquireTabOrSystemAudioStream() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    throw new Error("Tab/System audio capture requires Google Chrome or Microsoft Edge on http://127.0.0.1:5000.");
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {
        suppressLocalAudioPlayback: false,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
  } catch (err) {
    if (err && (err.name === "TypeError" || err.name === "OverconstrainedError")) {
      stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
    } else {
      throw err;
    }
  }
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error(
      "No audio track shared! Pick the Gemini tab (or Screen) and check 'Also share tab audio' / 'Share system audio'."
    );
  }
  return stream;
}

function pickSupportedRecorderMime() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return "";
}

async function startStreamRecording(cfg) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx || typeof MediaRecorder === "undefined") {
    els.backendNotice.textContent = "MediaRecorder / Web Audio API is unavailable in this browser.";
    return;
  }

  let stream = null;
  let liveCtx = null;
  let analyser = null;
  let source = null;
  let keepAliveAudio = null;
  let mediaRecorder = null;
  let timerId = null;
  let meterId = null;

  try {
    stream = await cfg.acquireStream();
    const audioOnlyStream = new MediaStream(stream.getAudioTracks());

    // Hidden muted audio sink keeps Chromium getDisplayMedia audio tracks actively flowing
    keepAliveAudio = document.createElement("audio");
    keepAliveAudio.muted = true;
    keepAliveAudio.playsInline = true;
    keepAliveAudio.srcObject = audioOnlyStream;
    keepAliveAudio.play().catch(() => {});

    liveCtx = new AudioCtx();
    if (liveCtx.state === "suspended") {
      liveCtx.resume().catch(() => {});
    }
    source = liveCtx.createMediaStreamSource(audioOnlyStream);
    analyser = liveCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);

    const mimeType = pickSupportedRecorderMime();
    const recChunks = [];
    mediaRecorder = mimeType ? new MediaRecorder(audioOnlyStream, { mimeType }) : new MediaRecorder(audioOnlyStream);
    mediaRecorder.ondataavailable = (evt) => {
      if (evt.data && evt.data.size > 0) recChunks.push(evt.data);
    };

    const recStopped = new Promise((resolve) => {
      mediaRecorder.addEventListener("stop", resolve, { once: true });
    });

    mediaRecorder.start(200);

    const liveBars = new Array(44).fill(18);
    const timeBuf = new Uint8Array(analyser.fftSize);
    const maxSeconds = 45;
    let elapsed = 0;

    meterId = setInterval(() => {
      if (!state.isRecording || !analyser) return;
      analyser.getByteTimeDomainData(timeBuf);
      let sumSq = 0;
      for (let i = 0; i < timeBuf.length; i += 1) {
        const norm = (timeBuf[i] - 128) / 128;
        sumSq += norm * norm;
      }
      const rms = Math.sqrt(sumSq / timeBuf.length);
      const barH = Math.max(18, Math.min(64, Math.round(18 + rms * 240)));
      liveBars.shift();
      liveBars.push(barH);
      renderWaveform(liveBars, null);
    }, 80);

    state.isRecording = true;
    syncRecordControls({ mode: cfg.mode, active: true, timerText: formatTimer(0) });
    els.audioFilename.textContent = `${cfg.filenamePrefix}_live.wav`;
    els.audioMeta.textContent = cfg.metaHint;
    els.backendNotice.textContent = cfg.noticeHint;

    const finalize = async () => {
      if (!state.isRecording) return;
      state.isRecording = false;
      state.recStopFn = null;
      if (timerId) clearInterval(timerId);
      if (meterId) clearInterval(meterId);

      try {
        if (mediaRecorder && mediaRecorder.state !== "inactive") {
          mediaRecorder.stop();
          await Promise.race([recStopped, new Promise((r) => setTimeout(r, 800))]);
        }
        if (keepAliveAudio) {
          keepAliveAudio.pause();
          keepAliveAudio.srcObject = null;
        }
        if (source) source.disconnect();
        if (analyser) analyser.disconnect();
        if (stream) stream.getTracks().forEach((t) => t.stop());
        if (liveCtx && liveCtx.state !== "closed") await liveCtx.close();

        syncRecordControls({ active: false });

        const rawBlob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        if (!rawBlob.size) {
          els.backendNotice.textContent = "No audio data recorded. Please make sure sound is playing and try again.";
          return;
        }

        const decodeCtx = new AudioCtx();
        let wavRes;
        try {
          const buf = await rawBlob.arrayBuffer();
          const decoded = await decodeCtx.decodeAudioData(buf);
          const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(11, 19);
          wavRes = await audioBufferToMonoWavFile(decoded, `${cfg.filenamePrefix}_${stamp}.wav`, true);
        } finally {
          if (decodeCtx.state !== "closed") decodeCtx.close().catch(() => {});
        }

        if (wavRes.durationSec < 0.25) {
          els.backendNotice.textContent = "Recording too short (<0.25s). Please capture at least 1–2 seconds of voice.";
          return;
        }
        if (wavRes.peak < 0.0012) {
          els.backendNotice.textContent =
            "Captured audio is SILENT (0% voice signal)! Make sure Gemini voice is actually playing and 'Share tab/system audio' is checked.";
          els.audioMeta.textContent = `Silent capture (${wavRes.durationSec.toFixed(2)}s · peak 0.0%)`;
          return;
        }

        await analyzeUploadedFile(wavRes.file);
      } catch (err) {
        syncRecordControls({ active: false });
        els.backendNotice.textContent = `Audio capture error: ${err.message || err}`;
      }
    };

    const audioTrack = stream.getAudioTracks()[0];
    if (audioTrack) {
      audioTrack.onended = () => finalize();
    }

    state.recStopFn = finalize;
    timerId = setInterval(() => {
      elapsed += 1;
      syncRecordControls({ mode: cfg.mode, active: true, timerText: formatTimer(elapsed) });
      if (elapsed >= maxSeconds) finalize();
    }, 1000);
  } catch (err) {
    state.isRecording = false;
    state.recStopFn = null;
    if (meterId) clearInterval(meterId);
    if (timerId) clearInterval(timerId);
    if (keepAliveAudio) keepAliveAudio.srcObject = null;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (liveCtx && liveCtx.state !== "closed") liveCtx.close().catch(() => {});
    syncRecordControls({ active: false });
    const msg = err && err.message ? err.message : String(err);
    els.backendNotice.textContent =
      err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")
        ? "Permission blocked in this view. Open http://127.0.0.1:5000 in Chrome/Edge and Allow audio capture."
        : msg;
  }
}

function handleRecordClick(mode) {
  if (state.isRecording && state.recStopFn) {
    state.recStopFn();
    return;
  }
  if (state.view !== "analyzer") {
    setView("analyzer");
  }
  if (mode === "system") {
    startStreamRecording({
      mode: "system",
      filenamePrefix: "tab_device_audio",
      metaHint: "Capturing Tab / System Audio -> 16 kHz Mono PCM...",
      noticeHint: "Capturing Tab/Device audio... Play Gemini voice now, then click Stop & Analyze.",
      acquireStream: acquireTabOrSystemAudioStream,
    });
    return;
  }
  startStreamRecording({
    mode: "mic",
    filenamePrefix: "mic_voice",
    metaHint: "Recording Raw Mic (AEC off) -> 16 kHz Mono PCM...",
    noticeHint: "Recording from microphone (echo cancellation OFF)... Click Stop & Analyze when done.",
    acquireStream: acquireRawMicStream,
  });
}

async function runBatchUpload(files) {
  const form = new FormData();
  Array.from(files).forEach((f) => form.append("audio", f));
  form.append("feature_type", state.featureType);
  form.append("model", state.model);
  const resp = await fetch("/api/batch-analyze", { method: "POST", body: form });
  const data = await resp.json();
  if (resp.ok && data.rows) {
    renderBatchRows(data.rows);
  }
}

function triggerDownload(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

// Event Listeners
els.btnToggleSidebar.addEventListener("click", toggleSidebarMenu);
if (els.btnCloseSidebar) {
  els.btnCloseSidebar.addEventListener("click", () => setMobileDrawer(false));
}
if (els.sidebarBackdrop) {
  els.sidebarBackdrop.addEventListener("click", () => setMobileDrawer(false));
}
window.addEventListener("resize", () => {
  if (!isMobileViewport()) setMobileDrawer(false);
});

els.sideLinks.forEach((btn) => {
  btn.addEventListener("click", () => setView(btn.dataset.view));
});

els.btnLight.addEventListener("click", () => setTheme("light"));
els.btnDark.addEventListener("click", () => setTheme("dark"));

els.modelSelect.addEventListener("change", (e) => {
  state.model = e.target.value;
  els.sidebarModelName.textContent = state.model === "baseline" ? "Baseline 2D CNN" : "Hybrid CNN-LSTM";
  if (state.uploadedFile) {
    analyzeUploadedFile(state.uploadedFile);
  } else {
    analyzeSample(state.activeSampleId);
  }
});

els.btnHeaderCta.addEventListener("click", () => {
  if (state.view === "batch") {
    els.batchFileInput.click();
  } else {
    setView("analyzer");
    els.fileInput.click();
  }
});

els.btnUpload.addEventListener("click", () => els.fileInput.click());
if (els.btnRecordMic) {
  els.btnRecordMic.addEventListener("click", () => handleRecordClick("mic"));
}
if (els.btnRecordSystem) {
  els.btnRecordSystem.addEventListener("click", () => handleRecordClick("system"));
}
if (els.btnHeaderMic) {
  els.btnHeaderMic.addEventListener("click", () => handleRecordClick("mic"));
}
if (els.btnHeaderSys) {
  els.btnHeaderSys.addEventListener("click", () => handleRecordClick("system"));
}
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) analyzeUploadedFile(e.target.files[0]);
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("drag-over");
});
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("drag-over"));
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files[0]) analyzeUploadedFile(e.dataTransfer.files[0]);
});

els.sampleChips.forEach((chip) => {
  chip.addEventListener("click", () => analyzeSample(chip.dataset.sample));
});

els.featBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.featureType = btn.dataset.feature;
    els.featBtns.forEach((b) => b.classList.toggle("active", b === btn));
    if (state.uploadedFile) analyzeUploadedFile(state.uploadedFile);
    else analyzeSample(state.activeSampleId);
  });
});

els.filterPills.forEach((pill) => {
  pill.addEventListener("click", () => {
    els.filterPills.forEach((p) => p.classList.toggle("active", p === pill));
    renderComparisonView(pill.dataset.scope);
  });
});

els.btnBatchUpload.addEventListener("click", () => els.batchFileInput.click());
els.batchFileInput.addEventListener("change", (e) => {
  if (e.target.files.length) runBatchUpload(e.target.files);
});
els.btnBatchReset.addEventListener("click", loadBatchPresets);

els.btnExportJson.addEventListener("click", () => {
  const payload = {
    exported_at: new Date().toISOString(),
    health: state.healthData,
    last_analysis: state.lastResult,
    benchmarks: state.benchmarksData,
  };
  triggerDownload("voiceguard_session_report.json", JSON.stringify(payload, null, 2), "application/json");
});

els.btnExportCsv.addEventListener("click", () => {
  const header = "filename,source,duration_sec,confidence_pct,verdict,mode\n";
  const lines = state.batchRows.map((r) => `"${r.filename}","${r.source}",${r.duration_sec},${r.confidence},${r.verdict},${r.mode}`).join("\n");
  triggerDownload("voiceguard_batch_predictions.csv", header + lines, "text/csv");
});

// Boot
setTheme("dark");
const initialView = new URLSearchParams(window.location.search).get("view");
if (initialView && VIEW_META[initialView]) {
  setView(initialView);
}
loadHealth();
loadBenchmarks();
loadBatchPresets();
loadDeliverables();
analyzeSample("spoof_demo");
