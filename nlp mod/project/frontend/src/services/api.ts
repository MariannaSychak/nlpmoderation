export type PredictResponse = {
  text: string;
  toxicity_score: number;
  label: "clean" | "toxic" | "very toxic";
  action: "allow" | "warn" | "block";
  warn_low: number;
  warn_high: number;
  per_label_scores: Record<string, number>;
  transcribed_text?: string | null;
};

export async function predictText(text: string): Promise<PredictResponse> {
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || data.error || "Prediction failed");
  return data;
}

export async function predictVoice(blob: Blob, filename = "recording.webm"): Promise<PredictResponse> {
  const fd = new FormData();
  fd.append("audio", blob, filename);
  const res = await fetch("/voice", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || data.error || "Voice failed");
  return data;
}

