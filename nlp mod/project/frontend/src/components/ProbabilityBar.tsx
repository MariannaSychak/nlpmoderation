import React from "react";

export function ProbabilityBar({
  score,
  warnLow,
  warnHigh
}: {
  score: number;
  warnLow: number;
  warnHigh: number;
}) {
  const pct = Math.round(score * 100);
  const gradient =
    "linear-gradient(90deg, #3ba55d 0%, #3ba55d 35%, #faa81a 70%, #ed4245 100%)";
  return (
    <div className="mt-3">
      <div className="flex justify-between text-xs text-discord-muted mb-2">
        <span>Toxicity</span>
        <span>
          <span className="font-semibold text-discord-text">{pct}%</span>{" "}
          <span className="ml-2">
            clean &lt; {warnLow.toFixed(2)} · warn {warnLow.toFixed(2)}–
            {warnHigh.toFixed(2)} · block &gt; {warnHigh.toFixed(2)}
          </span>
        </span>
      </div>
      <div className="h-2 rounded-full bg-white/10 overflow-hidden border border-white/10">
        <div
          className="h-full rounded-full"
          style={{ width: `${pct}%`, background: gradient }}
        />
      </div>
    </div>
  );
}

