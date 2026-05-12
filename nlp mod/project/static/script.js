/**
 * Discord-like chat client with toxicity visualization and voice moderation.
 * Логіка сесії: одне попередження-вікно при першому «warn»; 3× warn → бан; «block» (дуже токсичне) → миттєвий бан.
 */

const state = {
  users: [
    { name: "Astra", side: "left", color: "#57f287" },
    { name: "Kairo", side: "right", color: "#5865f2" },
    { name: "Nova", side: "left", color: "#faa81a" },
  ],
  selfIndex: 1,
  strikeCount: 0,
  warnedOnce: false,
  banned: false,
};

const els = {
  chat: document.getElementById("chat"),
  form: document.getElementById("composer-form"),
  input: document.getElementById("message-input"),
  send: document.getElementById("send-btn"),
  mic: document.getElementById("mic-btn"),
  upload: document.getElementById("upload-btn"),
  file: document.getElementById("audio-file"),
  toast: document.getElementById("toast-layer"),
  toastTitle: document.getElementById("toast-title"),
  toastBody: document.getElementById("toast-body"),
  toastOk: document.getElementById("toast-ok"),
  strikes: document.getElementById("session-strikes"),
};

const recorderState = {
  mediaRecorder: null,
  mediaStream: null,
  chunks: [],
  isRecording: false,
};

function nowTime() {
  const d = new Date();
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function severityClass(label, action) {
  if (action === "block" || label === "very toxic") return "msg-block";
  if (action === "warn" || label === "toxic") return "msg-warn";
  return "msg-clean";
}

function barGradient() {
  return "linear-gradient(90deg, #3ba55d 0%, #3ba55d 35%, #faa81a 65%, #ed4245 100%)";
}

function asciiBar(score) {
  const width = 18;
  const filled = Math.round(width * score);
  const empty = width - filled;
  return `${"█".repeat(filled)}${"░".repeat(empty)}`;
}

function updateStrikeUI() {
  if (!els.strikes) return;
  if (state.banned) {
    els.strikes.textContent = "Заблоковано";
    return;
  }
  els.strikes.textContent = `Попередження: ${state.strikeCount} / 3`;
}

function applySessionBan(reasonTitle, reasonBody) {
  if (state.banned) return;
  state.banned = true;
  els.input.disabled = true;
  els.send.disabled = true;
  els.mic.disabled = true;
  if (els.upload) els.upload.disabled = true;
  updateStrikeUI();
  showToast(reasonTitle, reasonBody);
}

function setRecordingUi(isRecording) {
  recorderState.isRecording = isRecording;
  if (isRecording) {
    els.mic.textContent = "Stop";
    els.mic.classList.add("danger");
    els.mic.title = "Stop recording and send";
    if (els.upload) els.upload.disabled = true;
  } else {
    els.mic.textContent = "Rec";
    els.mic.classList.remove("danger");
    els.mic.title = "Start live microphone recording";
    if (els.upload) els.upload.disabled = state.banned;
  }
}

/**
 * Після відповіді API: без зайвих вікон — одне попередження, лічильник, бан за правилами.
 */
function registerModerationSession(data) {
  if (state.banned) return;

  if (data.action === "allow") {
    return;
  }

  // Count both warn and block towards the 3-strike rule (no instant autoban).
  if (data.action === "warn" || data.action === "block") {
    state.strikeCount += 1;
    updateStrikeUI();
    if (state.strikeCount >= 3) {
      applySessionBan(
        "Бан за 3 попередження",
        "Накопичено 3 токсичні повідомлення. Чат заблоковано до перезавантаження сторінки."
      );
      return;
    }
    if (!state.warnedOnce) {
      state.warnedOnce = true;
      showToast(
        "Попередження модерації",
        "Повідомлення має ознаки токсичності. Далі спливаючих вікон не буде для кожного повідомлення — лише лічильник 0/3. Після 3 токсичних — бан."
      );
    }
  }
}

function appendMessage({ text, toxicity_score, label, action, transcribed_text, warn_low, warn_high }) {
  const user = state.users[state.selfIndex];
  const side = user.side;
  const row = document.createElement("div");
  row.className = `msg-row ${side} ${severityClass(label, action)}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.innerHTML = `<div class="username" style="color:${user.color}">${user.name}</div><div class="timestamp">${nowTime()}</div>`;

  const body = document.createElement("div");
  body.className = "message-text";
  if (transcribed_text) {
    body.innerHTML = `<div style="color:#b5bac1;font-size:12px;margin-bottom:6px;">Голос → текст</div>${escapeHtml(transcribed_text)}`;
  } else {
    body.textContent = text;
  }

  const barWrap = document.createElement("div");
  barWrap.className = "severity-bar";
  const score = Number(toxicity_score || 0);
  const pct = Math.round(score * 100);
  const confidence = `${pct}%`;
  const warnLow = Number.isFinite(Number(warn_low)) ? Number(warn_low) : 0.35;
  const warnHigh = Number.isFinite(Number(warn_high)) ? Number(warn_high) : 0.72;
  barWrap.innerHTML = `
    <div class="severity-label">
      <span>Toxicity</span>
      <span><span class="mono">${asciiBar(score)}</span> <strong>${pct}%</strong> · <strong>${label}</strong> · <strong>${action}</strong></span>
    </div>
    <div class="bar-track" aria-label="toxicity probability bar">
      <div class="bar-fill" style="width:${pct}%; background:${barGradient()}"></div>
    </div>
    <div class="chips">
      <span class="chip">score: ${score.toFixed(3)}</span>
      <span class="chip">confidence: ${confidence}</span>
      <span class="chip">clean &lt; ${warnLow.toFixed(2)} · warn ${warnLow.toFixed(2)}-${warnHigh.toFixed(2)} · block &gt; ${warnHigh.toFixed(2)}</span>
    </div>
  `;

  bubble.appendChild(meta);
  bubble.appendChild(body);
  bubble.appendChild(barWrap);
  row.appendChild(bubble);
  els.chat.appendChild(row);
  els.chat.scrollTop = els.chat.scrollHeight;
}

function escapeHtml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showToast(title, body) {
  els.toastTitle.textContent = title;
  els.toastBody.textContent = body;
  els.toast.classList.add("show");
}

function hideToast() {
  els.toast.classList.remove("show");
}

els.toastOk.addEventListener("click", hideToast);
els.toast.addEventListener("click", (e) => {
  if (e.target === els.toast) hideToast();
});

async function predictText(text) {
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Prediction failed");
  return data;
}

async function sendVoiceBlob(blob, filename = "recording.webm") {
  const fd = new FormData();
  fd.append("audio", blob, filename);
  const res = await fetch("/voice", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Voice moderation failed");
  return data;
}

els.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.banned) return;
  const text = els.input.value.trim();
  if (!text) return;
  els.send.disabled = true;
  try {
    const data = await predictText(text);
    appendMessage(data);
    registerModerationSession(data);
    els.input.value = "";
    rotateSpeaker();
  } catch (err) {
    showToast("Помилка запиту", err.message || String(err));
  } finally {
    els.send.disabled = state.banned;
    els.input.focus();
  }
});

function rotateSpeaker() {
  state.selfIndex = (state.selfIndex + 1) % state.users.length;
}

async function startLiveRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showToast("Mic not supported", "Your browser does not support live microphone recording.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream);
    recorderState.mediaStream = stream;
    recorderState.mediaRecorder = recorder;
    recorderState.chunks = [];

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) recorderState.chunks.push(event.data);
    });

    recorder.addEventListener("stop", async () => {
      try {
        const blob = new Blob(recorderState.chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size < 1024) {
          showToast("Recording too short", "Record at least 1-2 seconds and try again.");
          return;
        }
        const data = await sendVoiceBlob(blob);
        appendMessage({
          text: data.text,
          toxicity_score: data.toxicity_score,
          label: data.label,
          action: data.action,
          transcribed_text: data.transcribed_text || data.text,
        });
        registerModerationSession(data);
        rotateSpeaker();
      } catch (err) {
        showToast("Voice error", err.message || String(err));
      } finally {
        if (recorderState.mediaStream) {
          recorderState.mediaStream.getTracks().forEach((t) => t.stop());
        }
        recorderState.mediaRecorder = null;
        recorderState.mediaStream = null;
        recorderState.chunks = [];
        setRecordingUi(false);
      }
    });

    recorder.start();
    setRecordingUi(true);
  } catch (err) {
    showToast("Microphone access denied", err.message || "Allow microphone access and try again.");
  }
}

function stopLiveRecording() {
  if (!recorderState.mediaRecorder || recorderState.mediaRecorder.state === "inactive") return;
  recorderState.mediaRecorder.stop();
}

els.mic.addEventListener("click", async () => {
  if (state.banned) return;
  if (recorderState.isRecording) {
    stopLiveRecording();
    return;
  }
  await startLiveRecording();
});

if (els.upload) {
  els.upload.addEventListener("click", () => {
    if (!state.banned && !recorderState.isRecording) els.file.click();
  });
}

els.file.addEventListener("change", async () => {
  const file = els.file.files && els.file.files[0];
  els.file.value = "";
  if (!file || state.banned || recorderState.isRecording) return;
  els.mic.disabled = true;
  if (els.upload) els.upload.disabled = true;
  try {
    const data = await sendVoiceBlob(file, file.name);
    appendMessage({
      text: data.text,
      toxicity_score: data.toxicity_score,
      label: data.label,
      action: data.action,
      transcribed_text: data.transcribed_text || data.text,
    });
    registerModerationSession(data);
    rotateSpeaker();
  } catch (err) {
    showToast("Помилка голосу", err.message || String(err));
  } finally {
    els.mic.disabled = state.banned;
    if (els.upload) els.upload.disabled = state.banned;
  }
});

window.addEventListener("DOMContentLoaded", () => {
  els.input.focus();
  updateStrikeUI();
  setRecordingUi(false);
});
