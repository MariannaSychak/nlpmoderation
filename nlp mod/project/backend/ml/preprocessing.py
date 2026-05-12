from __future__ import annotations

import re
import string
from dataclasses import dataclass

import nltk
from nltk.corpus import stopwords


@dataclass
class TextPreprocessor:
    language: str = "english"

    def __post_init__(self) -> None:
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("stopwords", quiet=True)
        self._stop = set(stopwords.words(self.language))

    def normalize(self, text: str) -> str:
        t = (text or "").lower()
        t = re.sub(r"http\\S+|www\\S+", " ", t)
        t = re.sub(r"@\\w+", " ", t)
        t = (
            t.replace("@", "a")
            .replace("4", "a")
            .replace("0", "o")
            .replace("1", "i")
            .replace("3", "e")
            .replace("$", "s")
            .replace("!", "i")
        )
        # f*ck / f.u.c.k / f u c k -> fuck
        t = re.sub(r"(?<=\\w)[\\*\\-_.\\s]+(?=\\w)", "", t)
        # compress repeats
        t = re.sub(r"(.)\\1{2,}", r"\\1\\1", t)
        t = re.sub(r"\\s+", " ", t).strip()
        return t

    def preprocess(self, text: str) -> str:
        t = self.normalize(text)
        translator = str.maketrans("", "", string.punctuation)
        t = t.translate(translator)
        tokens = [w for w in t.split() if w and w not in self._stop]
        return " ".join(tokens)

