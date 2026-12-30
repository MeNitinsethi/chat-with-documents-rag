# Chat With Your Documents (RAG)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/chat-with-documents-rag/blob/main/notebook.ipynb)

Ask questions about your own documents and get answers that quote the exact
source, with a citation like `[leave-policy.txt:0]`. Fully offline: no paid
APIs, no data leaving your machine.

## The story, in plain words

**Why this is used.** Every company has answers buried in policy PDFs,
handbooks and guides. People waste time searching, or they ask a chatbot
that confidently invents an answer. This project fixes both problems: it
first *finds* the relevant passages in your documents (retrieval), then
answers only from those passages and shows its source. That pattern is
called RAG — Retrieval-Augmented Generation — and it is how most serious
enterprise AI assistants are built.

**Where else it is usable.** HR policy Q&A, customer-support knowledge
bases, legal contract search, studying from your own course notes, hospital
protocol lookup, and any "chat with this PDF" product.

**How Nitin can explain he worked on it.** "I built a RAG pipeline from
scratch: documents are split into overlapping chunks so context is never
cut mid-thought, each chunk is indexed with TF-IDF, and a question retrieves
the closest chunks by cosine similarity. The answer is extractive — it
quotes the best sentences with citations, so it cannot hallucinate. I also
designed an optional LLM hook: pass any generator function and the same
retrieved, cited context is handed to a local model for a fluent answer.
Starting with a transparent TF-IDF baseline before embeddings is the honest
engineering order — you can measure what embeddings actually add."

## Architecture

```
documents -> overlapping chunks -> TF-IDF index (NumPy matrix)
question  -> TF-IDF vector -> cosine similarity -> top chunks
          -> best sentences + citations   (extractive answer)
          -> or optional generator(question, cited context)  (LLM hook)
```

- `src/rag.py` — tokeniser, chunker, `TfidfIndex`, `DocumentChat`
  (`add_document`, `search`, `ask`), sample documents and demo.
- `tests/test_rag.py` — 8 unit tests (chunking, retrieval, citations,
  unknown questions, the LLM hook).
- `notebook.ipynb` — guided walkthrough with a similarity chart.

## Run it

```bash
pip install -r requirements.txt   # numpy only
python3 -m src.rag                # demo: 3 documents, 3 cited answers
python3 -m unittest discover -s tests -v
```

Use it in your own code:

```python
from src.rag import DocumentChat
chat = DocumentChat()
chat.add_document("handbook.txt", open("handbook.txt").read())
print(chat.ask("How many leave days do I get?").text)
```

## Honest limits

TF-IDF matches words, not meaning: "annual leave" will not match "vacation"
unless both words appear. That is exactly the gap embeddings fill, and the
index interface is shaped so an embedding model can replace TF-IDF later.

## Inspiration credit

Project idea inspired by the "30 AI Projects" list by Instagram
[@jaggs.hq](https://www.instagram.com/jaggs.hq), credited as a reference
only. All code here is original, written for Unwrapping AI.
