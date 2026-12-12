# ResolveAI | Enterprise IT Knowledge Assistant

A Python-based, local-first document retrieval application with optional retrieval-augmented generation (RAG). It helps employees find fictional IT policies, incident response procedures and troubleshooting guidance, with traceable source references.

## Features

- Markdown ingestion and section-aware chunking (up to 160 words per chunk).
- BM25 ranked lexical retrieval, implemented in Python without external libraries.
- Evidence threshold and explicit abstention when lexical evidence is insufficient.
- Local browser UI and JSON HTTP endpoint, plus command-line interface.
- Optional Ollama integration: retrieved context is included in the LLM prompt. Citation markers are checked for valid source indices; offline or invalid-output cases fall back to extractive retrieval.
- Automated unit tests, retrieval evaluation and a GitHub Actions test workflow.

## Architecture

```mermaid
flowchart TD
    A[Markdown knowledge base] --> B[Section chunking and tokenization]
    B --> C[BM25 index]
    Q[Question] --> C
    C --> D{Evidence gate}
    D -->|Insufficient| E[Abstain]
    D -->|Relevant| F[Ranked chunks]
    F --> G[Extractive answer]
    F --> H[Optional local Ollama LLM]
    H --> I{Citation markers valid?}
    I -->|Yes| J[Generated answer and sources]
    I -->|No or unavailable| G
```

## Quick start

Python 3.10+; no pip packages or API keys required. Run from the repository root.

```bash
python3 resolve.py ask "What is the P1 incident response target?"
python3 resolve.py serve
```

Open http://127.0.0.1:8000 in a browser. Stop the server with Ctrl+C. The default mode retrieves and returns a source passage verbatim; it does not use an LLM.

### Enable local RAG

Install and start [Ollama](https://ollama.com/). Use `ollama list` to check installed models, or pull a small model:

```bash
ollama pull qwen2.5:3b
python3 resolve.py --model qwen2.5:3b serve
```

The optional adapter uses the local `/api/generate` endpoint. See the [Ollama API docs](https://docs.ollama.com/api/generate). Choose any compatible installed model by name. The model download requires internet access. The optional live model path was not exercised during development in the sandbox; its citation and failure-handling logic is tested with mock generators. A successful generated response shows mode `rag`; `extractive` means it returned a source passage instead.

### Evaluate and test

```bash
python3 -m unittest discover -s tests -v
python3 resolve.py evaluate
```

Results on the included synthetic benchmark:

| Metric | Result |
| --- | --- |
| Knowledge documents / chunks | 12 / 24 |
| Evaluation questions | 18 (14 in-scope, 4 out-of-scope) |
| Source Recall@3 | 1.00 |
| Mean reciprocal rank@3 | 1.00 |
| Out-of-scope abstention | 1.00 |
| Unit tests | 13 passed |

These are small, hand-authored demonstration cases drawn from the knowledge base, not independent production performance or measures of LLM answer correctness.

## Project structure

```text
resolve-ai/
├── resolve.py            # ingestion, BM25, optional LLM, CLI and evaluation
├── webapp.py             # local HTTP server
├── index.html            # browser interface
├── knowledge/           # 12 fictional IT policy documents
├── tests/                # Python unittest suite
├── examples/             # evaluation cases, results and sample response
├── .github/workflows/    # continuous integration
└── README.md
```

## Custom knowledge

Add Markdown files to a directory and run `python3 resolve.py --knowledge /path/to/docs serve`. Restart to rebuild the in-memory index. A heading starts a new section. Use only documents you are authorized to process.

## Limitations and future work

BM25 is lexical rather than embedding-based semantic retrieval. The evidence threshold is a heuristic and may miss paraphrases or accept irrelevant passages. Citation validation checks marker indices, not whether each factual claim is entailed by the cited passage. The application is not a tool-calling agent, production access control system or secure multi-user service. The server binds only to loopback; it has no authentication. All provided policy documents are fictional. Future improvements: semantic embeddings, hybrid search, access control, persistent vector storage and independent evaluation of answer grounding.
