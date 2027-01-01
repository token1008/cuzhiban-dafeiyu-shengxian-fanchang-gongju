(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    file: null,
    duration: 0,
    preset: "plate",
    presets: {},
    model: null,
    models: {},
    jobId: null,
    polling: null,
    timer: null,
    startedAt: 0,
    busy: false,
  };

  // ---------- engine status ----------
  async function pollHealth() {
    const chip = $("engineChip");
    const text = $("engineText");
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      if (d.engine && d.engine.ready) {
        chip.classList.add("ready");
        chip.classList.remove("error");
        text.textContent = "引擎就绪 · Intel 核显 · 双声线";
        return true;
      }
      if (d.engine && d.engine.error) {
        chip.classList.add("error");
        text.textContent = "引擎加载失败";
        return true;
      }
      text.textContent = "正在唤醒引擎…";
      return false;
    } catch (e) {
      chip.classList.add("error");
      text.textContent = "后端未连接";
      return true;
    }
  }

  async function initHealth() {
    const done = await pollHealth();
    if (!done) setTimeout(initHealth, 1800);
  }

  // ---------- presets & sliders ----------
  async function loadPresets() {
    let data = null;
    try {
      const r = await fetch("/api/presets");
      data = await r.json();
    } catch (e) { /* fallback below */ }
    if (data && data.presets) {
      data.presets.forEach((p) => { state.presets[p.id] = p; });
    } else {
      state.presets = {
        dry: { id: "dry", label: "干声", wet: 0, rt60: 0, desc: "不加混响" },
        room: { id: "room", label: "小房间", wet: 0.2, rt60: 0.55, desc: "短促反射" },
        plate: { id: "plate", label: "板式", wet: 0.26, rt60: 1.15, desc: "明亮密集，流行人声常用" },
        hall: { id: "hall", label: "大厅", wet: 0.32, rt60: 2.1, desc: "宽阔空间" },
        cathedral: { id: "cathedral", label: "教堂", wet: 0.38, rt60: 3.2, desc: "长尾扩散" },
      };
    }
    const grid = $("presetGrid");
    grid.innerHTML = "";
    Object.values(state.presets).forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn" + (p.id === state.preset ? " active" : "");
      btn.dataset.preset = p.id;
      btn.innerHTML = `<span class="p-label">${p.label}</span><span class="p-rt">${p.rt60 ? p.rt60.toFixed(1) + "s" : "—"}</span>`;
      btn.title = p.desc || "";
      btn.addEventListener("click", () => selectPreset(p.id));
      grid.appendChild(btn);
    });
    syncPresetUI();
  }

  function selectPreset(id) {
    state.preset = id;
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === id);
    });
    const p = state.presets[id];
    if (p) {
      $("wetRange").value = Math.round((p.wet || 0) * 100);
      syncRange($("wetRange"), $("wetOut"), (v) => v + "%");
    }
    syncPresetUI();
  }

  function syncPresetUI() {
    const p = state.presets[state.preset];
    if (p) $("presetDesc").textContent = p.desc || "";
  }

  // ---------- voice models ----------
  async function loadModels() {
    let data = null;
    try {
      const r = await fetch("/api/models");
      data = await r.json();
    } catch (e) { /* fallback below */ }
    if (data && data.models && data.models.length) {
      data.models.forEach((m) => { state.models[m.id] = m; });
      state.model = data.default && state.models[data.default] ? data.default : data.models[0].id;
    } else {
      state.models = {
        feiyu: {
          id: "feiyu", label: "飞鱼声线 FeiyuVoice-RVC v1", short: "FeiyuVoice v1",
          desc: "40 kHz · RVC v2 · index 0.30", index_rate: 0.3, protect: 0.33,
        },
        dafeiyu: {
          id: "dafeiyu", label: "大肥鱼 RVC 演唱版 v1", short: "大肥鱼 RVC v1",
          desc: "48 kHz · RVC v2 · CC BY-NC 4.0", index_rate: 0.25, protect: 0.33,
        },
      };
      state.model = "feiyu";
    }
    const grid = $("modelGrid");
    if (!grid) return;
    grid.innerHTML = "";
    Object.values(state.models).forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-btn" + (m.id === state.model ? " active" : "");
      btn.dataset.model = m.id;
      btn.innerHTML = `<span class="m-label">${m.label}</span><span class="m-desc">${m.desc || ""}</span>`;
      btn.title = m.desc || "";
      btn.addEventListener("click", () => selectModel(m.id));
      grid.appendChild(btn);
    });
    syncModelUI();
  }

  function selectModel(id) {
    state.model = id;
    document.querySelectorAll(".model-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.model === id);
    });
    const m = state.models[id];
    if (m) {
      $("indexRange").value = Number(m.index_rate);
      $("protectRange").value = Number(m.protect);
      syncRange($("indexRange"), $("indexOut"), (v) => v.toFixed(2));
      syncRange($("protectRange"), $("protectOut"), (v) => v.toFixed(2));
    }
    syncModelUI();
  }

  function syncModelUI() {
    const m = state.models[state.model];
    if (m) $("modelDesc").textContent = m.desc || "";
  }

  function syncRange(input, out, fmt) {
    const min = parseFloat(input.min || "0");
    const max = parseFloat(input.max || "100");
    const v = parseFloat(input.value);
    const pct = max > min ? ((v - min) / (max - min)) * 100 : 0;
    input.style.setProperty("--fill", pct.toFixed(1) + "%");
    if (out) out.textContent = fmt(v);
  }

  function initSliders() {
    $("wetRange").addEventListener("input", (e) => {
      syncRange(e.target, $("wetOut"), (v) => v + "%");
    });
    $("pitchRange").addEventListener("input", (e) => {
      syncRange(e.target, $("pitchOut"), (v) => (v > 0 ? "+" + v : "" + v));
    });
    $("indexRange").addEventListener("input", (e) => {
      syncRange(e.target, $("indexOut"), (v) => v.toFixed(2));
    });
    $("protectRange").addEventListener("input", (e) => {
      syncRange(e.target, $("protectOut"), (v) => v.toFixed(2));
    });
  }

  // ---------- upload ----------
  function fmtSize(bytes) {
    if (bytes > 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + " MB";
    return Math.max(1, Math.round(bytes / 1024)) + " KB";
  }

  function fmtTime(sec) {
    if (!isFinite(sec)) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m + ":" + String(s).padStart(2, "0");
  }

  function setFile(file) {
    if (!file) return;
    if (state.busy) return;
    const okExt = /\.(wav|mp3|flac|m4a|ogg|aac|webm|mp4|opus)$/i.test(file.name);
    if (!okExt && !file.type.startsWith("audio/")) {
      showError("请选择音频文件（WAV / MP3 / FLAC / M4A）。");
      return;
    }
    if (file.size > 60 * 1024 * 1024) {
      showError("文件超过 60 MB 上限。");
      return;
    }
    clearError();
    state.file = file;
    $("dzIdle").hidden = true;
    $("dzFile").hidden = false;
    $("fileName").textContent = file.name;
    $("fileMeta").textContent = fmtSize(file.size) + " · 读取中…";
    const audio = $("inputAudio");
    const url = URL.createObjectURL(file);
    audio.src = url;
    audio.onloadedmetadata = () => {
      state.duration = audio.duration;
      $("fileMeta").textContent = `${fmtSize(file.size)} · ${fmtTime(audio.duration)} · ${Math.round(audio.duration)} 秒`;
      drawWave(file);
      updateReady();
    };
    updateReady();
  }

  async function drawWave(file) {
    const canvas = $("waveCanvas");
    try {
      const buf = await file.arrayBuffer();
      const AC = window.AudioContext || window.webkitAudioContext;
      const ctx = new AC();
      const decoded = await ctx.decodeAudioData(buf.slice(0));
      ctx.close();
      const data = decoded.getChannelData(0);
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 400;
      const h = 72;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      const g = canvas.getContext("2d");
      g.scale(dpr, dpr);
      g.clearRect(0, 0, w, h);
      const bars = Math.max(40, Math.floor(w / 3));
      const step = Math.floor(data.length / bars);
      g.fillStyle = "rgba(242,166,90,0.82)";
      for (let i = 0; i < bars; i++) {
        let peak = 0;
        const start = i * step;
        for (let j = 0; j < step; j += Math.max(1, Math.floor(step / 32))) {
          const v = Math.abs(data[start + j] || 0);
          if (v > peak) peak = v;
        }
        const bh = Math.max(1.5, Math.min(1, peak * 2.6) * (h - 8));
        const x = (i / bars) * w;
        g.fillRect(x, (h - bh) / 2, Math.max(1, w / bars - 1.4), bh);
      }
    } catch (e) {
      canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    }
  }

  function updateReady() {
    const btn = $("startBtn");
    if (state.busy) { btn.disabled = true; return; }
    btn.disabled = !state.file;
    btn.querySelector(".btn-label").textContent = state.file ? "开始合成" : "请先上传参考音";
  }

  function initDropzone() {
    const dz = $("dropzone");
    const input = $("fileInput");
    dz.addEventListener("click", (e) => {
      if (e.target.closest("#changeFile") || e.target.closest("audio")) return;
      if (!state.busy) input.click();
    });
    dz.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && !state.busy) { e.preventDefault(); input.click(); }
    });
    $("changeFile").addEventListener("click", (e) => { e.stopPropagation(); if (!state.busy) input.click(); });
    input.addEventListener("change", () => { if (input.files && input.files[0]) setFile(input.files[0]); input.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
    ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
    dz.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setFile(f);
    });
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => e.preventDefault());
  }

  // ---------- errors ----------
  function showError(msg) {
    const el = $("errorText");
    el.textContent = msg.replace(/\n/g, " ");
    el.hidden = false;
  }
  function clearError() { $("errorText").hidden = true; $("errorText").textContent = ""; }

  // ---------- progress ----------
  const STAGE_ORDER = ["decode", "separate", "convert", "clean", "reverb", "analyze"];

  function setStepper(stage, done) {
    document.querySelectorAll("#stepper li").forEach((li) => {
      const idx = STAGE_ORDER.indexOf(li.dataset.stage);
      const cur = STAGE_ORDER.indexOf(stage);
      li.classList.toggle("done", done || (cur >= 0 && idx < cur));
      li.classList.toggle("active", !done && idx === cur);
    });
  }

  function startTimer() {
    state.startedAt = Date.now();
    clearInterval(state.timer);
    state.timer = setInterval(() => {
      const t = (Date.now() - state.startedAt) / 1000;
      $("elapsedText").textContent = t.toFixed(1) + "s";
    }, 100);
  }
  function stopTimer() { clearInterval(state.timer); state.timer = null; }

  function beginProgress() {
    $("progressPanel").hidden = false;
    $("barFill").style.width = "4%";
    $("stageText").textContent = "排队中…";
    $("progressHint").textContent = state.duration
      ? `预计耗时约 ${Math.max(10, Math.round(state.duration * 0.6 + 10))} 秒（Intel 核显推理，含人声分离）`
      : "";
    setStepper("decode", false);
    startTimer();
  }

  function applyJob(job) {
    const stage = job.stage || "decode";
    $("stageText").textContent = job.message || "处理中…";
    $("barFill").style.width = Math.max(4, job.progress || 0) + "%";
    if (job.progress >= 20 && stage === "convert") {
      $("progressHint").textContent = "换声是耗时最长的步骤，请保持页面打开。";
    }
    setStepper(stage === "load" || stage === "queued" ? "decode" : stage, false);
  }

  // ---------- job submit & polling ----------
  async function startJob() {
    if (state.busy || !state.file) return;
    state.busy = true;
    clearError();
    $("resultBody").hidden = true;
    $("resultEmpty").hidden = false;
    $("startBtn").disabled = true;
    $("startBtn").classList.add("busy");
    $("startBtn").querySelector(".btn-label").textContent = "合成中…";
    beginProgress();

    const fd = new FormData();
    fd.append("file", state.file, state.file.name);
    fd.append("preset", state.preset);
    fd.append("wet", String((parseFloat($("wetRange").value) || 0) / 100));
    fd.append("cleanup", $("cleanupCheck").checked ? "true" : "false");
    fd.append("keep_bgm", $("keepBgmCheck").checked ? "true" : "false");
    if (state.model) fd.append("model", state.model);
    fd.append("pitch", $("pitchRange").value);
    fd.append("index_rate", $("indexRange").value);
    fd.append("protect", $("protectRange").value);

    try {
      const r = await fetch("/api/jobs", { method: "POST", body: fd });
      if (!r.ok) {
        let detail = "提交失败";
        try { const j = await r.json(); detail = j.detail || detail; } catch (e) {}
        throw new Error(detail);
      }
      const data = await r.json();
      state.jobId = data.job_id;
      pollJob();
    } catch (err) {
      failJob(err.message || String(err));
    }
  }

  function failJob(msg) {
    stopTimer();
    state.busy = false;
    $("startBtn").classList.remove("busy");
    $("startBtn").disabled = false;
    $("startBtn").querySelector(".btn-label").textContent = "开始合成";
    showError("合成失败：" + msg);
    setStepper("", false);
  }

  async function pollJob() {
    if (!state.jobId) return;
    try {
      const r = await fetch("/api/jobs/" + state.jobId);
      if (!r.ok) throw new Error("任务状态查询失败");
      const job = await r.json();
      if (job.status === "done") {
        stopTimer();
        renderResult(job.result);
        state.busy = false;
        $("startBtn").classList.remove("busy");
        $("startBtn").disabled = false;
        $("startBtn").querySelector(".btn-label").textContent = "开始合成";
        $("stageText").textContent = "完成";
        $("barFill").style.width = "100%";
        setStepper("analyze", true);
        return;
      }
      if (job.status === "error") {
        failJob(job.error || job.message || "未知错误");
        return;
      }
      applyJob(job);
      state.polling = setTimeout(pollJob, 900);
    } catch (err) {
      failJob(err.message || String(err));
    }
  }

  // ---------- result render ----------
  function renderResult(result) {
    const rep = result.report;
    const verdict = $("verdict");
    verdict.classList.remove("warn", "fail");
    if (rep.verdict === "warn") verdict.classList.add("warn");
    if (rep.verdict === "fail") verdict.classList.add("fail");

    $("scoreNum").textContent = rep.score;
    $("verdictChip").textContent = rep.verdict === "pass" ? "检测通过" : rep.verdict === "warn" ? "轻微瑕疵" : "检测未通过";
    $("verdictSummary").textContent = rep.summary;

    const bust = "?t=" + Date.now();
    $("finalAudio").src = result.audio.final_mp3 + bust;
    $("dryAudio").src = result.audio.dry_wav + bust;
    $("dlWav").href = result.audio.final_wav + bust;
    $("dlMp3").href = result.audio.final_mp3 + bust;
    $("dlDry").href = result.audio.dry_wav + bust;
    $("specImg").src = result.audio.spectrogram;

    const list = $("reportList");
    list.innerHTML = "";
    rep.items.forEach((it) => {
      const el = document.createElement("div");
      el.className = "report-item " + it.status;
      el.innerHTML = `
        <div class="ri-top">
          <span class="ri-label"><i class="ri-dot"></i>${it.label}</span>
          <span class="ri-value">${it.value}</span>
        </div>
        <span class="ri-hint">${it.hint || ""}</span>`;
      list.appendChild(el);
    });

    const o = result.options || {};
    const preset = (state.presets[o.preset] && state.presets[o.preset].label) || o.preset;
    const modelName = o.model_label || (state.models[o.model_id] && state.models[o.model_id].short) || "—";
    const parts = [
      `时长 ${result.duration.toFixed(1)}s`,
      `耗时 ${result.elapsed.toFixed(1)}s`,
      `声线 ${modelName}`,
      `混响 ${preset}${o.wet ? " · 湿声 " + Math.round(o.wet * 100) + "%" : ""}`,
      `移调 ${o.pitch > 0 ? "+" + o.pitch : o.pitch} st`,
      `Index ${Number(o.index_rate).toFixed(2)}`,
      `Protect ${Number(o.protect).toFixed(2)}`,
      o.cleanup ? "气口清理 开" : "气口清理 关",
      (() => {
        const sep = result.separation || {};
        if (sep.applied) return "原伴奏 已保留";
        if (o.keep_bgm === false) return "整曲换声";
        if (sep.error) return "分离失败 · 整曲换声";
        return "干声模式";
      })(),
      result.alignment && result.alignment.applied
        ? `对齐修正 ${Math.round(result.alignment.lag_ms || 0)}ms`
        : "对齐 原生",
    ];
    $("metaLine").innerHTML = parts.map((p) => `<span>${p}</span>`).join("");

    $("resultEmpty").hidden = true;
    $("resultBody").hidden = false;
    $("progressPanel").hidden = true;
    if (window.innerWidth < 880) {
      $("resultBody").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function resetResult() {
    $("resultBody").hidden = true;
    $("resultEmpty").hidden = false;
    $("progressPanel").hidden = true;
    $("finalAudio").removeAttribute("src");
    $("dryAudio").removeAttribute("src");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------- boot ----------
  function boot() {
    initSliders();
    initDropzone();
    ["wetRange", "pitchRange", "indexRange", "protectRange"].forEach((id) => {
      const el = $(id);
      syncRange(el, $(id.replace("Range", "Out")), (v) => {
        if (id === "wetRange") return v + "%";
        if (id === "pitchRange") return v > 0 ? "+" + v : "" + v;
        return Number(v).toFixed(2);
      });
    });
    $("startBtn").addEventListener("click", startJob);
    $("againBtn").addEventListener("click", resetResult);
    loadPresets();
    loadModels();
    initHealth();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
