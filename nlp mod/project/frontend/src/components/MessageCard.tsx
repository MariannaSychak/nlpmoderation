import React from "react";
import { ProbabilityBar } from "./ProbabilityBar";
import type { PredictResponse } from "../services/api";

function borderColor(action: PredictResponse["action"]) {
  if (action === "block") return "border-discord-block/60";
  if (action === "warn") return "border-discord-warn/60";
  return "border-discord-clean/40";
}

export function MessageCard({
  username,
  side,
  text,
  moderation
}: {
  username: string;
  side: "left" | "right";
  text: string;
  moderation: PredictResponse;
}) {
  return (
    <div className={`w-full flex ${side === "right" ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[760px] w-[92%] sm:w-auto rounded-2xl border ${borderColor(
          moderation.action
        )} bg-discord-panel shadow-card px-4 py-3`}
      >
        <div className="flex items-baseline justify-between gap-3 mb-1">
          <div className="font-semibold text-sm">{username}</div>
          <div className="text-xs text-discord-muted">
            {moderation.label} · {moderation.action} · {moderation.toxicity_score.toFixed(3)}
          </div>
        </div>
        {moderation.transcribed_text ? (
          <div className="text-xs text-discord-muted mb-2">Voice transcription</div>
        ) : null}
        <div className="whitespace-pre-wrap break-words text-sm leading-relaxed">{text}</div>
        <ProbabilityBar
          score={moderation.toxicity_score}
          warnLow={moderation.warn_low}
          warnHigh={moderation.warn_high}
        />
      </div>
    </div>
  );
}

