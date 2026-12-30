"""Chat with your documents: TF-IDF retrieval + extractive cited answers.

No paid APIs and no network calls. Documents are split into overlapping
chunks, indexed with TF-IDF, and a question is answered by quoting the most
relevant sentences together with a citation such as ``[policy.txt:2]``.

Optional LLM hook: pass any callable ``generator(question, context) -> str``
to :meth:`DocumentChat.ask`. When supplied, the retrieved chunks are handed
to that callable (for example a locally hosted model you run yourself) and
its text is returned with the same citations appended. Without a generator
the answer is purely extractive, so the project runs fully offline.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "how", "when", "where", "why", "do", "does", "did", "in", "on", "of",
    "to", "for", "and", "or", "with", "by", "at", "from", "it", "this",
    "that", "i", "you", "we", "they", "can", "should", "me", "my", "our",
}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.-]*")
_SENTENCE = re.compile(r"[^.!?]+[.!?]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def chunk_text(text: str, chunk_words: int = 60, overlap_words: int = 15) -> list[str]:
    """Split text into overlapping word windows so context is never cut off."""
    if chunk_words <= 0 or not 0 <= overlap_words < chunk_words:
        raise ValueError("need 0 <= overlap_words < chunk_words")
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap_words
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), step)]


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}:{self.chunk_id}]"


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


@dataclass
class Answer:
    question: str
    text: str
    hits: list[SearchHit] = field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return [h.chunk.citation for h in self.hits]


class TfidfIndex:
    """A small TF-IDF index over text chunks, backed by a NumPy matrix."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vocabulary: dict[str, int] = {}
        self.idf = np.zeros(0)
        self.matrix = np.zeros((0, 0))

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        tokenised = [tokenize(c.text) for c in self.chunks]
        vocab = sorted({t for toks in tokenised for t in toks})
        self.vocabulary = {t: i for i, t in enumerate(vocab)}
        n_docs = max(len(self.chunks), 1)
        doc_freq = Counter(t for toks in tokenised for t in set(toks))
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[t])) + 1.0 for t in vocab]
        )
        matrix = np.zeros((len(self.chunks), len(vocab)))
        for row, toks in enumerate(tokenised):
            for tok, count in Counter(toks).items():
                matrix[row, self.vocabulary[tok]] = count
        if matrix.size:
            matrix = matrix * self.idf
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self.matrix = matrix / np.where(norms == 0, 1.0, norms)
        else:
            self.matrix = matrix

    def _query_vector(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self.vocabulary))
        for tok, count in Counter(tokenize(query)).items():
            if tok in self.vocabulary:
                vec[self.vocabulary[tok]] = count
        vec = vec * self.idf if vec.size else vec
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        if not self.chunks or top_k <= 0:
            return []
        scores = self.matrix @ self._query_vector(query)
        order = np.argsort(scores)[::-1][:top_k]
        return [SearchHit(self.chunks[i], float(scores[i]))
                for i in order if scores[i] > 0]


class DocumentChat:
    """Add local documents, then ask questions and get cited answers."""

    def __init__(self, chunk_words: int = 60, overlap_words: int = 15) -> None:
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self._chunks: list[Chunk] = []
        self.index = TfidfIndex()
        self._dirty = False

    def add_document(self, doc_id: str, text: str) -> int:
        """Index one document; returns how many chunks were created."""
        pieces = chunk_text(text, self.chunk_words, self.overlap_words)
        self._chunks.extend(Chunk(doc_id, i, p) for i, p in enumerate(pieces))
        self._dirty = True
        return len(pieces)

    def add_documents(self, documents: dict[str, str]) -> int:
        return sum(self.add_document(k, v) for k, v in documents.items())

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _ensure_index(self) -> None:
        if self._dirty:
            self.index.build(self._chunks)
            self._dirty = False

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        self._ensure_index()
        return self.index.search(query, top_k)

    @staticmethod
    def _best_sentences(question: str, hits: list[SearchHit],
                        max_sentences: int = 2) -> list[str]:
        q_terms = set(tokenize(question))
        scored: list[tuple[float, str]] = []
        for hit in hits:
            sentences = _SENTENCE.findall(hit.chunk.text) or [hit.chunk.text]
            for sentence in sentences:
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap:
                    scored.append((overlap + hit.score,
                                   f"{sentence.strip()} {hit.chunk.citation}"))
        scored.sort(key=lambda item: item[0], reverse=True)
        seen, picked = set(), []
        for _, sentence in scored:
            if sentence not in seen:
                seen.add(sentence)
                picked.append(sentence)
            if len(picked) >= max_sentences:
                break
        return picked

    def ask(self, question: str, top_k: int = 3,
            generator: Optional[Callable[[str, str], str]] = None) -> Answer:
        """Answer extractively with citations, or via an optional LLM hook.

        ``generator`` receives ``(question, context)`` where context is the
        retrieved chunks prefixed by their citations. It may call a local
        model; this project itself never makes a network request.
        """
        hits = self.search(question, top_k)
        if not hits:
            return Answer(question,
                          "I could not find anything relevant in the documents.",
                          [])
        if generator is not None:
            context = "\n".join(f"{h.chunk.citation} {h.chunk.text}" for h in hits)
            text = generator(question, context).strip()
            cites = " ".join(h.chunk.citation for h in hits)
            return Answer(question, f"{text}\nSources: {cites}", hits)
        sentences = self._best_sentences(question, hits)
        if not sentences:  # fall back to quoting the single best chunk
            top = hits[0]
            sentences = [f"{top.chunk.text.strip()} {top.chunk.citation}"]
        text = " ".join(sentences)
        used = [h for h in hits if h.chunk.citation in text]
        return Answer(question, text, used or hits[:1])


SAMPLE_DOCUMENTS = {
    "leave-policy.txt": (
        "Employees receive 24 days of annual leave each year. Leave requests "
        "must be submitted at least two weeks in advance through the HR "
        "portal. Sick leave requires a medical certificate after three "
        "consecutive days. Unused annual leave can be carried over up to "
        "five days into the next year."
    ),
    "ml-guide.txt": (
        "Gradient boosting builds many small decision trees in sequence. "
        "Each new tree corrects the errors of the previous trees, which is "
        "why gradient boosting often wins tabular data competitions. The "
        "learning rate controls how much each tree contributes, and a "
        "smaller learning rate usually needs more trees."
    ),
    "expenses.txt": (
        "Business travel expenses are reimbursed within ten working days. "
        "Hotel costs are capped at 150 dollars per night unless a manager "
        "approves a higher amount in advance. Keep every receipt and attach "
        "it to the expense claim in the finance system."
    ),
}


def demo(documents: Optional[dict[str, str]] = None,
         questions: Optional[Iterable[str]] = None) -> list[Answer]:
    chat = DocumentChat()
    chat.add_documents(documents or SAMPLE_DOCUMENTS)
    answers = []
    for question in questions or [
        "How many days of annual leave do employees get?",
        "Why does gradient boosting work well on tabular data?",
        "What is the hotel cost cap for business travel?",
    ]:
        answer = chat.ask(question)
        answers.append(answer)
        print(f"Q: {question}\nA: {answer.text}\n")
    return answers


if __name__ == "__main__":
    demo()
