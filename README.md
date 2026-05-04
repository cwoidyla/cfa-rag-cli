# CFA RAG CLI

A command-line tool for asking natural-language questions against a corpus of CFA study materials (Level 1, 2, and 3 — 2022–2025 editions) using retrieval-augmented generation (RAG).

## How it works

1. **Chunking** — each document is split into 1,000-token chunks with a 50-token overlap so embeddings stay precise and retrieval returns the right passage rather than an entire volume.
2. **Indexing** — chunks are embedded with OpenAI's `text-embedding-3-small` (1,536 dimensions) and stored in a FAISS flat L2 index on disk.
3. **Retrieval** — at query time the top 10 most similar chunks are retrieved from the index.
4. **Generation** — the retrieved chunks are passed to `gpt-4o` as context to synthesize an answer.
5. **Citations** — every response lists the source CFA volumes whose chunks contributed to the answer, with an optional flag to print the raw chunk text.

**Query routing** — `--query` uses a `RouterQueryEngine` backed by `gpt-4o` that automatically selects between two engines per question:
- **BookScopedSummaryEngine** (`tree_summarize`) for broad questions: *"summarize key fixed income concepts"*, *"what are the main themes in portfolio management?"*
- **VectorStoreIndex** (top-10 similarity) for specific facts: *"what is the Macaulay duration formula?"*, *"explain the difference between LIFO and FIFO"*

**Hierarchical summarization** — instead of passing all ~9,000 nodes through `gpt-4o`, summarization queries first select the most relevant books via cosine similarity against per-book embeddings stored in `storage/book_embeddings.json`, then run `tree_summarize` on only those books' nodes (default: top 3). This reduces the node count by ~30–50x and cuts summarization time and cost proportionally. Use `--top-books N` to widen or narrow the scope.

**Chat mode** uses `condense_question` — follow-up questions are first condensed with prior conversation history into a single standalone query before hitting the index, so context carries across turns without inflating the retrieval prompt.

**Stack:** [llama-index](https://github.com/run-llama/llama_index) · [FAISS](https://github.com/facebookresearch/faiss) · [OpenAI](https://platform.openai.com/) · Python 3.10+

## Setup

### 1. Clone and create a virtual environment

```bash
git clone git@github.com:cwoidyla/cfa-rag-cli.git
cd cfa-rag-cli
python -m venv .venv
source .venv/bin/activate        
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

### 4. Add documents

Place `.txt` files in the `docs/` folder. The tool reads all `.txt` files in that directory.

```
cfa-rag-cli/
└── docs/
    ├── CFA LV1 2025 - Volume 01 - Quantitative Methods.txt
    ├── CFA LV2 2024 - Volume 01 - ...
    └── ...
```

> The corpus this tool was built for is 46 `.txt` files — CFA Level 1 (2025), Level 2 (2024), Level 3 (2024), and Prerequisite (2024) official volumes, plus Schweser Notes/Quicksheets/Secret Sauce (2023–2024), Wiley's CFA Program Exam Review (LV1 2023), and Equity Asset Valuation (Pinto & Henry). All files were extracted from PDF in advance; no PDF conversion step is required.

### 5. Build the index

Embeds all documents and saves a FAISS index to `storage/`. Also generates `storage/book_embeddings.json` — one embedding per source file used to scope summarization queries. Only needed once, or when documents change.

```bash
python main.py --index
```

> This calls the OpenAI embeddings API and may take several minutes for large corpora.

**Incremental updates:** `--index` is smart about re-runs. It tracks a SHA-256 hash of every file in `storage/file_manifest.json`. If you add new files and nothing else changed, only the new files are embedded and inserted — existing chunks are untouched. If any file is modified or removed, a full rebuild runs automatically.

## Usage

### Single query

```bash
python main.py --query "What is the Macaulay duration formula?"
python main.py --query "Explain the differences between LIFO and FIFO"
```

### Interactive chat

Multi-turn conversation with memory — follow-up questions retain prior context.

```bash
python main.py --chat
```

Type `exit` or `quit` to end the session.

### Show source citations

Append `--sources` to any mode to print the source CFA volumes whose chunks contributed to the answer.

```bash
python main.py --query "What is the Sharpe ratio?" --sources
python main.py --chat --sources
```

### Show source chunks

Append `--chunks` to print the full retrieved passage text alongside source citations (implies `--sources`).

```bash
python main.py --query "What is the Sharpe ratio?" --chunks
python main.py --chat --chunks
```

### Investment analysis (AnalystZero mode)

Run a structured Buy / Hold / Sell analysis grounded in CFA methodology. Provide a plain-English description of the stock and its key inputs:

```bash
python main.py --analyze "AAPL trading at $180, TTM EPS $6.50, 5yr revenue growth 8%, beta 1.2, WACC est. 9%"
python main.py --analyze "TSLA at $250, P/E 60x, FCF negative, beta 2.1, high growth expectations" --sources
```

The analysis runs three targeted retrievals from the CFA index — valuation methodology, risk frameworks, and behavioral biases — then synthesizes them into four labeled sections: **VALUATION**, **RISK ASSESSMENT**, **BEHAVIORAL BIAS CHECK**, and **RECOMMENDATION**.

### Rebuild the index and query in one step

```bash
python main.py --index --query "What is convexity?"
```

### All flags

| Flag | Description |
|------|-------------|
| `--index` | (Re)build the FAISS index from `docs/` |
| `--query TEXT` | Ask a single question and exit |
| `--analyze TEXT` | Run a structured CFA-grounded investment analysis (AnalystZero) |
| `--chat` | Interactive multi-turn chat session |
| `--sources` | Print source document citations for each answer |
| `--chunks` | Print retrieved chunk text alongside source citations (implies `--sources`) |
| `--top-books N` | Number of books to scope summarization to (default: `3`) |
| `--docs PATH` | Path to documents folder (default: `./docs`) |
| `--store PATH` | Path to index storage folder (default: `./storage`) |
| `--verbose` | Enable DEBUG-level logging |

## Logs

Every session writes a timestamped log file to `logs/`:

```
logs/
├── session_20250425_143012.log
├── session_20250425_151847.log
└── ...
```

Each log captures all stdout (answers, source citations, chunk text) and all Python logger messages (INFO/DEBUG/WARNING). In chat mode the user's input lines are also written to the log so the full conversation is preserved.

Log files are created automatically — no setup required. The `logs/` directory is excluded from version control.

## Project structure

```
cfa-rag-cli/
├── docs/          # Source .txt files (not committed)
├── storage/       # Persisted FAISS index + book_embeddings.json
├── logs/          # Per-session log files (not committed)
├── main.py        # CLI entry point
├── requirements.txt
├── .env           # OpenAI API key (not committed)
└── .gitignore
```

## .gitignore

Make sure `docs/` and `.env` are excluded:

```
.env
docs/
.venv/
__pycache__/
```
