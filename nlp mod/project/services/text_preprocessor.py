
from __future__ import annotations

import re
import string
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:
    

    def __init__(self, language: str = "english") -> None:
        self._language = language
        self._stop_words: Optional[set[str]] = None
        self._lemmatizer: Optional[WordNetLemmatizer] = None
        self._ensure_nltk_stopwords()
        self._ensure_wordnet()

    def _ensure_wordnet(self) -> None:
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        self._lemmatizer = WordNetLemmatizer()

    def _ensure_nltk_stopwords(self) -> None:
        
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("stopwords", quiet=True)
        self._stop_words = set(stopwords.words(self._language))

    @staticmethod
    def _regex_clean(text: str) -> str:
       
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = (
            text.replace("@", "a")
            .replace("4", "a")
            .replace("0", "o")
            .replace("1", "i")
            .replace("3", "e")
            .replace("$", "s")
            .replace("!", "i")
        )
        text = re.sub(r"(?<=\w)[\*\-_.]+(?=\w)", "", text)
        def _join_spelled(m: re.Match) -> str:
            return m.group(0).replace(" ", "")

        text = re.sub(r"\b(?:[a-z]\s+){2,}[a-z]\b", _join_spelled, text)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text: str) -> str:
        
        if text is None:
            return ""
        cleaned = self._regex_clean(str(text))
        translator = str.maketrans("", "", string.punctuation)
        no_punct = cleaned.translate(translator)
        tokens = [t for t in no_punct.split() if t and t not in self._stop_words]
        if self._lemmatizer is not None:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)
