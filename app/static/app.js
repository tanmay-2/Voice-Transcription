const state = {
  selectedFile: null,
  lastResult: null,
  ws: null,
  audioCtx: null,
  micStream: null,
  processor: null,
};

const $ = (id) => document.getElementById(id);

function formatTime(sec) {
  const total = Math.max(0, Number(sec) || 0);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = (total % 60).toFixed(2).padStart(5, "0");
  return h > 0
    ? `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${s}`
    : `${String(m).padStart(2, "0")}:${s}`;
}

function formatSrtTime(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const h = Math.floor(totalMs / 3600000);
  const m = Math.floor((totalMs % 3600000) / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

// --- Tabs ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// --- Health status ---
async function refreshHealth() {
  const strip = $("statusStrip");
  try {
    const res = await fetch("/health");
    const h = await res.json();
    strip.innerHTML = `
      <span class="pill pill-ok">● Online</span>
      <span class="pill">${h.whisperModel} (${h.device}/${h.computeType})</span>
      <span class="pill">VAD: ${h.vadBackend}</span>
      <span class="pill">Jobs: ${h.jobBackend}</span>
      <span class="pill">RAG: ${h.ragBackend}</span>
    `;
  } catch {
    strip.innerHTML = `<span class="pill">Offline</span>`;
  }
}
refreshHealth();

// --- File selection & media preview ---
function setSelectedFile(file) {
  state.selectedFile = file;
  $("uploadError").classList.add("hidden");
  const audioEl = $("audioPreview");
  const videoEl = $("videoPreview");
  const previewWrap = $("mediaPreviewWrap");

  if (!file) {
    $("dropzoneTitle").textContent = "Drop audio or video file here, or click to browse";
    $("dropzoneMeta").textContent = "No file selected";
    $("transcribeBtn").disabled = true;
    previewWrap.classList.add("hidden");
    audioEl.src = "";
    videoEl.src = "";
    return;
  }

  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  $("dropzoneTitle").textContent = file.name;
  $("dropzoneMeta").textContent = `${sizeMb} MB`;
  $("transcribeBtn").disabled = false;

  const url = URL.createObjectURL(file);
  const ext = file.name.split(".").pop().toLowerCase();
  const isVideo = ["mp4", "mov", "mkv", "avi", "webm"].includes(ext);

  previewWrap.classList.remove("hidden");
  if (isVideo) {
    audioEl.classList.add("hidden");
    audioEl.src = "";
    videoEl.classList.remove("hidden");
    videoEl.src = url;
  } else {
    videoEl.classList.add("hidden");
    videoEl.src = "";
    audioEl.classList.remove("hidden");
    audioEl.src = url;
  }
}

$("fileInput").addEventListener("change", (e) => {
  setSelectedFile(e.target.files[0] || null);
});

const dropzone = $("dropzone");
["dragenter", "dragover"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) setSelectedFile(file);
});

$("clearUploadBtn").addEventListener("click", () => {
  $("fileInput").value = "";
  setSelectedFile(null);
  $("progressWrap").classList.add("hidden");
  $("transcriptOutput").value = "";
  $("segmentsList").innerHTML = "No segments yet.";
  $("segmentsList").classList.add("empty-state");
  $("resultMeta").innerHTML = `<span class="meta-item">Waiting for upload...</span>`;
  $("insightsCard").classList.add("hidden");
  $("copyTranscriptBtn").disabled = true;
  $("downloadTxtBtn").disabled = true;
  $("downloadSrtBtn").disabled = true;
  state.lastResult = null;
});

function seekPreview(seconds) {
  const videoEl = $("videoPreview");
  const audioEl = $("audioPreview");
  const active = !videoEl.classList.contains("hidden") ? videoEl : audioEl;
  if (active && active.src) {
    active.currentTime = seconds;
    active.play().catch(() => {});
  }
}

function renderResult(data) {
  state.lastResult = data;
  $("transcriptOutput").value = data.transcriptionText || "";
  $("copyTranscriptBtn").disabled = !data.transcriptionText;
  $("downloadTxtBtn").disabled = !data.transcriptionText;
  $("downloadSrtBtn").disabled = !(data.segments && data.segments.length);

  const langProb = data.languageProbability ? ` (${Math.round(data.languageProbability * 100)}%)` : "";
  $("resultMeta").innerHTML = `
    <span class="meta-item">File: ${data.fileName}</span>
    <span class="meta-item">Mode: ${data.task}</span>
    <span class="meta-item">Language: ${data.language || "unknown"}${langProb}</span>
    <span class="meta-item">Duration: ${data.durationSeconds ? data.durationSeconds + "s" : "n/a"}</span>
    <span class="meta-item">Time: ${data.processingTimeMs} ms</span>
    <span class="meta-item">Device: ${data.device}</span>
    ${data.indexedForRag ? `<span class="meta-item">RAG Indexed ✓</span>` : ""}
  `;

  const segList = $("segmentsList");
  if (!data.segments || data.segments.length === 0) {
    segList.className = "segments-list empty-state";
    segList.textContent = "No segments returned.";
  } else {
    segList.className = "segments-list";
    segList.innerHTML = "";
    data.segments.forEach((seg) => {
      const div = document.createElement("div");
      div.className = "segment-item";

      const head = document.createElement("div");
      head.className = "segment-head";

      const timeBtn = document.createElement("button");
      timeBtn.className = "time-btn";
      timeBtn.type = "button";
      timeBtn.textContent = `${formatTime(seg.start)} → ${formatTime(seg.end)}`;
      timeBtn.addEventListener("click", () => seekPreview(seg.start));
      head.appendChild(timeBtn);

      if (seg.speaker) {
        const sp = document.createElement("span");
        sp.className = "speaker-tag";
        sp.textContent = seg.speaker;
        head.appendChild(sp);
      }

      const body = document.createElement("div");
      body.textContent = seg.text;

      div.appendChild(head);
      div.appendChild(body);
      segList.appendChild(div);
    });
  }

  if (data.insights) {
    $("insightsCard").classList.remove("hidden");
    $("insightsProvider").textContent = data.insights.provider || "heuristic";
    $("insightsSummary").textContent = data.insights.summary || "No summary generated.";
    $("insightsSentiment").textContent = data.insights.sentiment || "neutral";

    const actionsEl = $("insightsActions");
    actionsEl.innerHTML = "";
    const items = data.insights.actionItems || [];
    if (items.length === 0) {
      const li = document.createElement("li");
      li.textContent = "No explicit action items detected.";
      actionsEl.appendChild(li);
    } else {
      items.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item;
        actionsEl.appendChild(li);
      });
    }

    const topicsEl = $("insightsTopics");
    topicsEl.innerHTML = "";
    (data.insights.keyTopics || []).forEach((topic) => {
      const span = document.createElement("span");
      span.className = "topic-tag";
      span.textContent = topic;
      topicsEl.appendChild(span);
    });
  } else {
    $("insightsCard").classList.add("hidden");
  }
}

function setProgress(pct, stage) {
  $("progressWrap").classList.remove("hidden");
  $("progressBar").style.width = `${pct}%`;
  $("progressPct").textContent = `${pct}%`;
  $("progressStage").textContent = stage;
}

function showUploadError(msg) {
  const err = $("uploadError");
  err.textContent = msg;
  err.classList.remove("hidden");
}

$("transcribeBtn").addEventListener("click", async () => {
  if (!state.selectedFile) return;
  $("uploadError").classList.add("hidden");
  $("transcribeBtn").disabled = true;

  const params = new URLSearchParams({
    task: $("taskSelect").value,
    diarize: String($("optDiarize").checked),
    summarize: String($("optSummarize").checked),
    index_rag: String($("optRag").checked),
  });
  const lang = $("languageInput").value.trim();
  if (lang) params.set("language", lang);

  const form = new FormData();
  form.append("file", state.selectedFile);

  try {
    if ($("optAsync").checked) {
      setProgress(5, "uploading");
      const res = await fetch(`/api/v2/jobs?${params.toString()}`, { method: "POST", body: form });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || "Job creation failed");

      const jobId = payload.data.jobId;
      await new Promise((resolve, reject) => {
        const es = new EventSource(`/api/v2/jobs/${jobId}/events`);
        es.onmessage = (ev) => {
          const job = JSON.parse(ev.data);
          setProgress(job.progress || 0, job.stage || job.status);
          if (job.status === "completed") {
            es.close();
            renderResult(job.result);
            resolve();
          } else if (job.status === "failed") {
            es.close();
            reject(new Error(job.error || "Transcription job failed"));
          }
        };
        es.onerror = () => {
          es.close();
          reject(new Error("Lost connection to job progress stream"));
        };
      });
    } else {
      setProgress(35, "transcribing");
      const res = await fetch(`/api/v2/transcription/upload?${params.toString()}`, {
        method: "POST",
        body: form,
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || "Transcription failed");
      setProgress(100, "completed");
      renderResult(payload.data);
    }
  } catch (err) {
    showUploadError(err.message);
  } finally {
    $("transcribeBtn").disabled = !state.selectedFile;
  }
});

// --- Copy & Downloads ---
$("copyTranscriptBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("transcriptOutput").value);
  $("copyTranscriptBtn").textContent = "Copied!";
  setTimeout(() => ($("copyTranscriptBtn").textContent = "Copy"), 1200);
});

function triggerDownload(filename, content) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

$("downloadTxtBtn").addEventListener("click", () => {
  if (!state.lastResult) return;
  triggerDownload(`${state.lastResult.fileName}.txt`, state.lastResult.transcriptionText);
});

$("downloadSrtBtn").addEventListener("click", () => {
  if (!state.lastResult || !state.lastResult.segments) return;
  const srt = state.lastResult.segments
    .map((s, idx) => {
      const prefix = s.speaker ? `[${s.speaker}] ` : "";
      return `${idx + 1}\n${formatSrtTime(s.start)} --> ${formatSrtTime(s.end)}\n${prefix}${s.text}\n`;
    })
    .join("\n");
  triggerDownload(`${state.lastResult.fileName}.srt`, srt);
});

// --- Live Microphone WebSocket Streaming ---
function downsampleTo16kInt16(float32Buffer, inputRate) {
  const targetRate = 16000;
  if (inputRate === targetRate) {
    const out = new Int16Array(float32Buffer.length);
    for (let i = 0; i < float32Buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const newLength = Math.round(float32Buffer.length / ratio);
  const out = new Int16Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32Buffer.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += float32Buffer[j];
    const avg = sum / Math.max(1, end - start);
    const s = Math.max(-1, Math.min(1, avg));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function appendLiveEntry(text, meta) {
  const feed = $("liveFeed");
  if (feed.querySelector(".empty-state")) feed.innerHTML = "";
  const item = document.createElement("div");
  item.className = "live-entry";
  item.innerHTML = `<div class="hint">${meta}</div><div></div>`;
  item.lastChild.textContent = text;
  feed.appendChild(item);
  feed.scrollTop = feed.scrollHeight;
}

async function stopLiveMic() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "flush" }));
    state.ws.close();
  }
  state.ws = null;
  if (state.processor) {
    state.processor.disconnect();
    state.processor = null;
  }
  if (state.micStream) {
    state.micStream.getTracks().forEach((t) => t.stop());
    state.micStream = null;
  }
  if (state.audioCtx) {
    await state.audioCtx.close();
    state.audioCtx = null;
  }
  $("micMeter").style.width = "0%";
  $("wsBadge").textContent = "Disconnected";
  $("wsBadge").className = "pill pill-muted";
  $("startMicBtn").disabled = false;
  $("flushMicBtn").disabled = true;
  $("stopMicBtn").disabled = true;
}

$("startMicBtn").addEventListener("click", async () => {
  $("liveError").classList.add("hidden");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.micStream = stream;

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/live-transcription`);
    state.ws = ws;

    ws.onopen = () => {
      $("wsBadge").textContent = "Connected";
      $("wsBadge").className = "pill pill-ok";
      const lang = $("liveLangInput").value.trim() || null;
      ws.send(
        JSON.stringify({
          type: "config",
          task: $("liveTaskSelect").value,
          language: lang,
        })
      );
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "final" || msg.type === "partial") {
        appendLiveEntry(msg.text, `${msg.task} · lang: ${msg.language || "auto"}`);
      } else if (msg.type === "error") {
        $("liveError").textContent = msg.message;
        $("liveError").classList.remove("hidden");
      }
    };

    ws.onclose = () => {
      $("wsBadge").textContent = "Disconnected";
      $("wsBadge").className = "pill pill-muted";
    };

    const audioCtx = new AudioContext();
    state.audioCtx = audioCtx;
    const source = audioCtx.createMediaStreamSource(stream);
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    state.processor = processor;

    processor.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      $("micMeter").style.width = `${Math.min(100, Math.round(rms * 500))}%`;

      if (ws.readyState === WebSocket.OPEN) {
        const pcm16 = downsampleTo16kInt16(input, audioCtx.sampleRate);
        ws.send(pcm16.buffer);
      }
    };

    source.connect(processor);
    processor.connect(audioCtx.destination);

    $("startMicBtn").disabled = true;
    $("flushMicBtn").disabled = false;
    $("stopMicBtn").disabled = false;
  } catch (err) {
    $("liveError").textContent = `Microphone error: ${err.message}`;
    $("liveError").classList.remove("hidden");
    await stopLiveMic();
  }
});

$("flushMicBtn").addEventListener("click", () => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "flush" }));
  }
});

$("stopMicBtn").addEventListener("click", stopLiveMic);

// --- RAG Search & Q&A ---
function renderRagMatches(matches) {
  const list = $("ragMatchesList");
  if (!matches || matches.length === 0) {
    list.className = "segments-list empty-state";
    list.textContent = "No matching indexed transcript segments found.";
    return;
  }
  list.className = "segments-list";
  list.innerHTML = "";
  matches.forEach((m) => {
    const div = document.createElement("div");
    div.className = "segment-item";
    div.innerHTML = `
      <div class="segment-head">
        <span class="time-btn">${m.fileName} · ${formatTime(m.start)}–${formatTime(m.end)}</span>
        ${m.speaker ? `<span class="speaker-tag">${m.speaker}</span>` : ""}
        <span class="meta-item">score: ${m.score}</span>
      </div>
      <div></div>
    `;
    div.lastElementChild.textContent = m.text;
    list.appendChild(div);
  });
}

$("ragAskBtn").addEventListener("click", async () => {
  const q = $("ragQueryInput").value.trim();
  if (!q) return;
  const fileName = $("ragFileFilter").value.trim() || null;
  const res = await fetch("/api/v2/rag/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q, topK: 5, fileName }),
  });
  const payload = await res.json();
  $("ragAnswerBox").classList.remove("hidden");
  $("ragProvider").textContent = payload.data.provider;
  $("ragAnswerText").textContent = payload.data.answer;
  renderRagMatches(payload.data.sources);
});

$("ragSearchBtn").addEventListener("click", async () => {
  const q = $("ragQueryInput").value.trim();
  if (!q) return;
  const fileName = $("ragFileFilter").value.trim() || null;
  const res = await fetch("/api/v2/rag/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: q, topK: 5, fileName }),
  });
  const payload = await res.json();
  $("ragAnswerBox").classList.add("hidden");
  renderRagMatches(payload.data);
});

$("manualSummarizeBtn").addEventListener("click", async () => {
  const text = $("manualSummaryInput").value.trim();
  if (!text) return;
  const res = await fetch("/api/v2/ai/summarize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const payload = await res.json();
  const d = payload.data;
  const out = $("manualSummaryOutput");
  out.classList.remove("hidden");
  out.innerHTML = `
    <div class="card-header-row">
      <strong>Summary (${d.provider})</strong>
      <span class="pill pill-muted">${d.sentiment}</span>
    </div>
    <p></p>
    <strong>Topics:</strong> ${(d.keyTopics || []).join(", ") || "none"}<br/>
    <strong>Action Items:</strong> ${(d.actionItems || []).join(" | ") || "none"}
  `;
  out.querySelector("p").textContent = d.summary;
});
