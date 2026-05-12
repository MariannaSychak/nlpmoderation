from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd


def _normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


_SLANG = {
    "you": ["u", "ya"],
    "are": ["r", "ur"],
    "your": ["ur", "yr"],
    "please": ["pls", "plz"],
    "thanks": ["thx"],
    "because": ["cuz"],
    "people": ["ppl"],
}

_TOXIC_INJECT = [
    "idiot",
    "stupid",
    "trash",
    "garbage",
    "noob",
    "shut up",
]

_CLEAN_TEMPLATES = [
    "gg wp",
    "nice play",
    "good luck have fun",
    "i love you",
    "sorry my bad",
    "thanks for the help",
    "we can win next round",
    "let's focus and play as a team",
]


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    choice = rng.choice(["double", "swap", "drop"])
    if choice == "double":
        i = rng.randrange(1, len(word) - 1)
        return word[:i] + word[i] + word[i:]  # duplicate char
    if choice == "swap" and len(word) >= 4:
        i = rng.randrange(1, len(word) - 2)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if choice == "drop":
        i = rng.randrange(1, len(word) - 1)
        return word[:i] + word[i + 1 :]
    return word


def _apply_slang(tokens: List[str], rng: random.Random) -> List[str]:
    out = []
    for t in tokens:
        if t in _SLANG and rng.random() < 0.25:
            out.append(rng.choice(_SLANG[t]))
        else:
            out.append(t)
    return out


def _apply_typos(tokens: List[str], rng: random.Random) -> List[str]:
    out = []
    for t in tokens:
        if rng.random() < 0.12:
            out.append(_typo(t, rng))
        else:
            out.append(t)
    return out


def _maybe_inject_toxic(tokens: List[str], rng: random.Random) -> List[str]:
    if rng.random() < 0.35:
        inj = rng.choice(_TOXIC_INJECT).split()
        pos = rng.randrange(0, len(tokens) + 1)
        return tokens[:pos] + inj + tokens[pos:]
    return tokens


def _augment_sentence(text: str, rng: random.Random, is_toxic: bool) -> str:
    base = _normalize_text(text)
    tokens = base.split()
    if not tokens:
        return base
    tokens = _apply_slang(tokens, rng)
    tokens = _apply_typos(tokens, rng)
    if is_toxic:
        tokens = _maybe_inject_toxic(tokens, rng)
    return _normalize_text(" ".join(tokens))


def _load_binary_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if {"text", "label"}.issubset(df.columns):
        df = df.rename(columns={"text": "comment_text"}).copy()
        df["label"] = df["label"].astype(int)
        df["comment_text"] = df["comment_text"].astype(str).map(_normalize_text)
        df = df[df["comment_text"].str.len() > 0]
        df = df.drop_duplicates(subset=["comment_text", "label"]).reset_index(drop=True)
        return df[["comment_text", "label"]]
    raise ValueError("Expected columns: text,label")


def build_cleaned_dataset(
    src_path: Path,
    dst_path: Path,
    target_rows: int,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    df = _load_binary_csv(src_path)
    toxic = df[df["label"] == 1]["comment_text"].tolist()
    clean = df[df["label"] == 0]["comment_text"].tolist()

    clean = clean + [_normalize_text(x) for x in _CLEAN_TEMPLATES]
    clean = list(dict.fromkeys(clean))
    toxic = list(dict.fromkeys(toxic))

    half = target_rows // 2
    out_texts: List[str] = []
    out_labels: List[int] = []

    def emit(text: str, label: int) -> None:
        out_texts.append(text)
        out_labels.append(label)

    for t in toxic[: min(len(toxic), half // 4)]:
        emit(t, 1)
    for t in clean[: min(len(clean), half // 4)]:
        emit(t, 0)

    while sum(out_labels) < half:
        base = rng.choice(toxic) if toxic else rng.choice(_TOXIC_INJECT)
        emit(_augment_sentence(base, rng, is_toxic=True), 1)
    while (len(out_labels) - sum(out_labels)) < half:
        base = rng.choice(clean) if clean else rng.choice(_CLEAN_TEMPLATES)
        emit(_augment_sentence(base, rng, is_toxic=False), 0)

    out = pd.DataFrame({"text": out_texts, "label": out_labels})
    out["text"] = out["text"].astype(str).map(_normalize_text)
    out = out[out["text"].str.len() > 0]
    out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    while len(out) < target_rows:
        label = 1 if rng.random() < 0.5 else 0
        base = rng.choice(toxic if label == 1 else clean)
        out.loc[len(out)] = [_augment_sentence(base, rng, is_toxic=bool(label)), label]
        if len(out) % 500 == 0:
            out = out.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst_path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default="data/train.csv")
    ap.add_argument("--dst", type=str, default="data/cleaned_train.csv")
    ap.add_argument("--rows", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_cleaned_dataset(Path(args.src), Path(args.dst), target_rows=args.rows, seed=args.seed)
    print(f"Wrote {args.dst}")


if __name__ == "__main__":
    main()

