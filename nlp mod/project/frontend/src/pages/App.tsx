import React, { useEffect, useMemo, useRef, useState } from "react";
import { MessageCard } from "../components/MessageCard";
import { predictText, predictVoice, type PredictResponse } from "../services/api";
import { connectWs, type WSMessage } from "../services/ws";

type ChatMsg = {
  id: string;
  username: string;
  text: string;
  moderation: PredictResponse;
  side: "left" | "right";
};

const USERS = [
  { name: "Astra", side: "left" as const },
  { name: "Kairo", side: "right" as const },
  { name: "Nova", side: "left" as const }
];

export function App() {
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [text, setText] = useState("");
  const [strike, setStrike] = useState(0);
  const [warnedOnce, setWarnedOnce] = useState(false);
  const [banned, setBanned] = useState(false);
  const [recording, setRecording] = useState(false);
  const mediaRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);

  const user = useMemo(() => USERS[messages.length % USERS.length], [messages.length]);

  function applyModeration(m: PredictResponse) {
    if (banned) return;
    if (m.action === "allow") return;
    if (m.action === "block") {
      setBanned(true);
      alert("Blocked: very toxic message. Chat disabled until reload.");
      return;
    }
    if (m.action === "warn") {
      setStrike((s) => {
        const ns = s + 1;
        if (ns >= 3) {
          setBanned(true);
          alert("Banned after 3 toxic warnings. Reload to reset session.");
        } else if (!warnedOnce) {
          setWarnedOnce(true);
          alert("Warning: toxic content detected. Further warnings tracked (3 -> ban).");
        }
        return ns;
      });
    }
  }

  async function sendText() {
    if (banned) return;
    const t = text.trim();
    if (!t) return;
    const res = await predictText(t);
    const msg: ChatMsg = { id: crypto.randomUUID(), username: user.name, text: t, moderation: res, side: user.side };
    setMessages((m) => [...m, msg]);
    setText("");
    applyModeration(res);
  }

  async function startRecording() {
    if (banned) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const rec = new MediaRecorder(stream);
    chunksRef.current = [];
    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || "audio/webm" });
      if (blob.size < 1024) return;
      const res = await predictVoice(blob);
      const shownText = res.transcribed_text || res.text;
      const msg: ChatMsg = {
        id: crypto.randomUUID(),
        username: user.name,
        text: shownText,
        moderation: res,
        side: user.side
      };
      setMessages((m) => [...m, msg]);
      applyModeration(res);
    };
    mediaRef.current = rec;
    rec.start();
    setRecording(true);
  }

  function stopRecording() {
    if (!mediaRef.current) return;
    mediaRef.current.stop();
    mediaRef.current = null;
    setRecording(false);
  }

  useEffect(() => {
    const ws = connectWs((m: WSMessage) => {
      // optional: you can render server-side history/messages here
    });
    return () => ws.close();
  }, []);

  return (
    <div className="h-screen grid grid-cols-[280px_1fr]">
      <aside className="bg-discord-sidebar border-r border-white/10 p-4 flex flex-col gap-4">
        <div className="font-extrabold tracking-wide">
          Squad Voice + Text
          <div className="text-xs font-medium text-discord-muted mt-1">
            Automated NLP-Based Moderation
          </div>
        </div>
        <div className="bg-discord-panel border border-white/10 rounded-xl p-3 text-sm text-discord-muted">
          <div className="font-semibold text-discord-text"># ranked-queue</div>
          <div className="mt-2 space-y-2">
            {USERS.map((u) => (
              <div key={u.name} className="flex items-center gap-2">
                <div className="w-2.5 h-2.5 rounded-full bg-discord-clean" />
                <div>{u.name}</div>
              </div>
            ))}
          </div>
        </div>
        <div className="bg-discord-panel border border-white/10 rounded-xl p-3 text-xs text-discord-muted leading-relaxed">
          ML: TF-IDF (1–2 grams) + LightGBM + probability calibration. Voice: Whisper/Vosk → same pipeline.
        </div>
      </aside>

      <main className="flex flex-col min-w-0">
        <header className="h-14 bg-discord-bg border-b border-white/10 px-5 flex items-center justify-between">
          <div className="font-bold"># ranked-queue · moderation preview</div>
          <div className="flex gap-2 items-center">
            <div className="text-xs text-discord-muted border border-white/10 px-3 py-1 rounded-full">
              Warnings: {banned ? "BANNED" : `${strike} / 3`}
            </div>
            <div className="text-xs text-discord-muted border border-white/10 px-3 py-1 rounded-full">
              FastAPI · LightGBM · STT
            </div>
          </div>
        </header>

        <section className="flex-1 overflow-y-auto scrollbar p-5 space-y-4 bg-gradient-to-b from-discord-panel to-discord-bg">
          {messages.map((m) => (
            <MessageCard key={m.id} username={m.username} side={m.side} text={m.text} moderation={m.moderation} />
          ))}
        </section>

        <footer className="bg-discord-panel border-t border-white/10 p-4">
          <div className="max-w-5xl mx-auto flex gap-2">
            <input
              className="flex-1 bg-discord-sidebar border border-white/10 rounded-xl px-3 py-3 outline-none focus:ring-2 focus:ring-discord-accent/40"
              placeholder="Message #ranked-queue"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") sendText();
              }}
              disabled={banned}
            />
            <button
              className="px-4 py-3 rounded-xl bg-discord-accent hover:bg-discord-accent/90 font-semibold"
              onClick={sendText}
              disabled={banned}
            >
              Send
            </button>
            <button
              className={`px-4 py-3 rounded-xl font-semibold ${recording ? "bg-discord-block" : "bg-white/10 hover:bg-white/15"}`}
              onClick={() => (recording ? stopRecording() : startRecording())}
              disabled={banned}
              title="Record voice"
            >
              {recording ? "Stop" : "Rec"}
            </button>
          </div>
          <div className="max-w-5xl mx-auto mt-2 text-xs text-discord-muted">
            Tip: train the model first with <code>python -m backend.ml.train</code>, then start API and frontend.
          </div>
        </footer>
      </main>
    </div>
  );
}

