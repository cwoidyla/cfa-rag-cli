import argparse
import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

EMBED_DIM = 1536  # text-embedding-3-small
DOCS_DIR = "./docs"
STORAGE_DIR = "./storage"
LOGS_DIR = "./logs"


class _Tee:
    """Write to both the original stream and a log file simultaneously."""
    def __init__(self, stream, log_file):
        self._stream = stream
        self._log = log_file

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _setup_session_log(logs_dir: str):
    os.makedirs(logs_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(logs_dir, f"session_{ts}.log")
    log_file = open(log_path, "w", buffering=1, encoding="utf-8")

    sys.stdout = _Tee(sys.__stdout__, log_file)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logging.getLogger().addHandler(file_handler)

    log.info("Session log: %s", log_path)
    return log_file, log_path


def _normalize_ocr(text: str) -> str:
    text = re.sub(r'\bO (?=CFA\b)', '© ', text)           # O CFA → © CFA
    text = re.sub(r'\b0((?:19|20)\d{2})\b', r'©\1', text) # 02023 → ©2023
    return text


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _embed_texts(texts: list, model: str = "text-embedding-3-small") -> list:
    import openai
    client = openai.OpenAI()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


def _build_book_embeddings(documents: list, storage_dir: str, existing: dict = None) -> dict:
    """Embed first-2000-char descriptor for each unique source file; merge with existing."""
    book_texts: dict = {}
    for doc in documents:
        fname = doc.metadata.get("file_name", "unknown")
        if fname not in book_texts:
            book_texts[fname] = doc.text[:2000]

    if existing:
        book_texts = {f: t for f, t in book_texts.items() if f not in existing}

    if book_texts:
        log.info("Embedding book descriptors for %d file(s) ...", len(book_texts))
        fnames = list(book_texts.keys())
        vecs = _embed_texts([book_texts[f] for f in fnames])
        new_entries = dict(zip(fnames, vecs))
    else:
        new_entries = {}

    result = {**(existing or {}), **new_entries}
    os.makedirs(storage_dir, exist_ok=True)
    out_path = os.path.join(storage_dir, "book_embeddings.json")
    with open(out_path, "w") as fh:
        json.dump(result, fh)
    log.info("Book embeddings saved: %d total entries → %s", len(result), out_path)
    return result


def select_relevant_books(query: str, storage_dir: str, top_k: int = 3) -> list:
    """Return the top-k most relevant book filenames by cosine similarity to query."""
    import numpy as np

    emb_path = os.path.join(storage_dir, "book_embeddings.json")
    if not os.path.exists(emb_path):
        log.warning("book_embeddings.json not found — cannot scope by book.")
        return []

    with open(emb_path) as fh:
        book_embeddings = json.load(fh)

    if not book_embeddings:
        return []

    q = np.array(_embed_texts([query])[0])
    scores = {}
    for fname, vec in book_embeddings.items():
        b = np.array(vec)
        scores[fname] = float(np.dot(q, b) / (np.linalg.norm(q) * np.linalg.norm(b) + 1e-9))

    top_k = min(top_k, len(scores))
    selected = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
    log.info("Top-%d books selected: %s", top_k, selected)
    return selected


def build_and_save_index(docs_dir: str, storage_dir: str):
    import faiss
    from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.vector_stores.faiss import FaissVectorStore

    Settings.chunk_size = 1000
    Settings.chunk_overlap = 50

    # Compute SHA-256 of every .txt file currently in docs_dir
    all_txt = sorted(f for f in os.listdir(docs_dir) if f.endswith(".txt"))
    current = {f: _file_sha256(os.path.join(docs_dir, f)) for f in all_txt}

    manifest_path = os.path.join(storage_dir, "file_manifest.json")
    index_exists = os.path.exists(os.path.join(storage_dir, "docstore.json"))
    old_manifest: dict = {}
    if index_exists and os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            old_manifest = json.load(fh)

    new_files     = [f for f in current   if f not in old_manifest]
    changed_files = [f for f in current   if f in old_manifest and current[f] != old_manifest[f]]
    removed_files = [f for f in old_manifest if f not in current]

    if old_manifest and not new_files and not changed_files and not removed_files:
        book_emb_path = os.path.join(storage_dir, "book_embeddings.json")
        if not os.path.exists(book_emb_path):
            log.info("Index up to date but book_embeddings.json missing — generating now ...")
            docs = SimpleDirectoryReader(
                input_dir=docs_dir,
                required_exts=[".txt"],
                raise_on_error=True,
            ).load_data()
            docs = [doc.model_copy(update={"text": _normalize_ocr(doc.text)}) for doc in docs]
            _build_book_embeddings(docs, storage_dir)
        else:
            log.info("Index is already up to date — nothing to do.")
        return load_index(storage_dir)

    # Incremental only when the index exists, no files were changed or removed
    incremental = bool(old_manifest) and index_exists and not changed_files and not removed_files

    if incremental:
        log.info("Incremental update: embedding %d new file(s): %s", len(new_files), new_files)
        documents = SimpleDirectoryReader(
            input_files=[os.path.join(docs_dir, f) for f in new_files],
            raise_on_error=True,
        ).load_data()
    else:
        if changed_files:
            log.info("Changed files detected (%s) — performing full rebuild.", changed_files)
        elif removed_files:
            log.info("Removed files detected (%s) — performing full rebuild.", removed_files)
        log.info("Loading documents from %s ...", docs_dir)
        documents = SimpleDirectoryReader(
            input_dir=docs_dir,
            required_exts=[".txt"],
            raise_on_error=True,
        ).load_data()

    log.info("Loaded %d document sections.", len(documents))
    documents = [doc.model_copy(update={"text": _normalize_ocr(doc.text)}) for doc in documents]

    # Build / update book-level embeddings for hierarchical summarization
    book_emb_path = os.path.join(storage_dir, "book_embeddings.json")
    existing_book_embs: dict = {}
    if incremental and os.path.exists(book_emb_path):
        with open(book_emb_path) as fh:
            existing_book_embs = json.load(fh)
    _build_book_embeddings(documents, storage_dir, existing=existing_book_embs)

    parser = SentenceSplitter(chunk_size=Settings.chunk_size, chunk_overlap=Settings.chunk_overlap)
    nodes = parser.get_nodes_from_documents(documents, show_progress=True)
    log.info("Parsed %d total nodes.", len(nodes))

    seen: set = set()
    unique_nodes = []
    for node in nodes:
        h = hashlib.sha256(node.text.strip().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique_nodes.append(node)
    log.info("After dedup: %d unique nodes (removed %d).", len(unique_nodes), len(nodes) - len(unique_nodes))

    if incremental:
        index = load_index(storage_dir)
        log.info("Inserting %d new nodes into existing index ...", len(unique_nodes))
        index.insert_nodes(unique_nodes)
    else:
        faiss_index = faiss.IndexFlatL2(EMBED_DIM)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        log.info("Building vector index (this may take several minutes) ...")
        index = VectorStoreIndex(
            unique_nodes,
            storage_context=storage_context,
            show_progress=True,
        )

    os.makedirs(storage_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=storage_dir)

    with open(manifest_path, "w") as fh:
        json.dump(current, fh, indent=2, sort_keys=True)
    log.info("Manifest updated: %d file(s) tracked.", len(current))
    log.info("Index saved to %s", storage_dir)
    return index


def load_index(storage_dir: str):
    from llama_index.core import load_index_from_storage, StorageContext
    from llama_index.vector_stores.faiss import FaissVectorStore

    log.info("Loading index from %s ...", storage_dir)
    vector_store = FaissVectorStore.from_persist_dir(storage_dir)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store, persist_dir=storage_dir
    )
    index = load_index_from_storage(storage_context=storage_context)
    log.info("Index loaded.")
    return index


class BookScopedSummaryEngine:
    """Selects top-k relevant books by embedding similarity, then summarizes only their nodes."""

    def __init__(self, index: Any, storage_dir: str, top_k: int = 3):
        self._index = index
        self._storage_dir = storage_dir
        self._top_k = top_k

    def query(self, query_str_or_bundle):
        from llama_index.core import SummaryIndex
        from llama_index.core.schema import QueryBundle

        query_str = query_str_or_bundle.query_str if isinstance(query_str_or_bundle, QueryBundle) else query_str_or_bundle
        selected = select_relevant_books(query_str, self._storage_dir, self._top_k)
        all_nodes = list(self._index.storage_context.docstore.docs.values())

        if selected:
            selected_set = set(selected)
            filtered = [n for n in all_nodes if n.metadata.get("file_name") in selected_set]
            log.info(
                "Summarizing %d nodes from %d selected book(s) (full corpus: %d nodes).",
                len(filtered), len(selected), len(all_nodes),
            )
        else:
            filtered = all_nodes
            log.info("No book embeddings found; falling back to full corpus (%d nodes).", len(all_nodes))

        summary_index = SummaryIndex(filtered)
        engine = summary_index.as_query_engine(response_mode="tree_summarize", use_async=False)
        return engine.query(query_str)


def get_query_engine(index=None, storage_dir: str = STORAGE_DIR, top_k: int = 3):
    from llama_index.core.query_engine import RouterQueryEngine
    from llama_index.core.selectors import PydanticSingleSelector
    from llama_index.core.tools import QueryEngineTool

    if index is None:
        index = load_index(storage_dir)

    n_total = len(index.storage_context.docstore.docs)

    summary_tool = QueryEngineTool.from_defaults(
        query_engine=BookScopedSummaryEngine(index=index, storage_dir=storage_dir, top_k=top_k),
        description=(
            "Useful for summarization questions about the CFA material. "
            "Automatically scopes to the most relevant books before summarizing, "
            "e.g. 'summarize key portfolio management concepts'."
        ),
    )
    vector_tool = QueryEngineTool.from_defaults(
        query_engine=index.as_query_engine(similarity_top_k=10),
        description=(
            "Useful for retrieving specific facts, formulas, or definitions "
            "from the CFA material, e.g. 'what is the Macaulay duration formula?'"
        ),
    )

    query_engine = RouterQueryEngine(
        selector=PydanticSingleSelector.from_defaults(),
        query_engine_tools=[summary_tool, vector_tool],
    )
    log.info("Router query engine ready (book-scoped summary + vector, top_k=%d, corpus=%d nodes).", top_k, n_total)
    return query_engine


def print_sources(response, show_chunks: bool = False):
    if not getattr(response, "source_nodes", None):
        return
    print("Sources:")
    for i, node in enumerate(response.source_nodes, 1):
        fname = node.metadata.get("file_name", "unknown")
        print(f"  [{i}] {fname}")
        if show_chunks:
            print(f"      {node.text.strip()}\n")


def run_analysis(stock_description: str, index=None, storage_dir: str = STORAGE_DIR, show_sources: bool = False, show_chunks: bool = False):
    import openai

    if not stock_description.strip():
        log.error("--analyze requires a non-empty stock description.")
        return

    if index is None:
        index = load_index(storage_dir)

    retriever = index.as_retriever(similarity_top_k=5)

    log.info("Retrieving CFA valuation methodology ...")
    val_nodes = retriever.retrieve(
        "DCF discounted cash flow intrinsic value P/E EV/EBITDA relative valuation equity"
    )
    log.info("Retrieving CFA risk frameworks ...")
    risk_nodes = retriever.retrieve(
        "CAPM beta systematic unsystematic risk equity risk premium required rate of return"
    )
    log.info("Retrieving CFA behavioral finance frameworks ...")
    bias_nodes = retriever.retrieve(
        "behavioral biases anchoring overconfidence confirmation bias recency bias investment"
    )

    def _nodes_to_text(nodes):
        return "\n\n---\n\n".join(n.node.text.strip() for n in nodes) if nodes else "(no relevant content retrieved)"

    system_prompt = (
        "You are AnalystZero, an AI research analyst grounded strictly in CFA-level methodology.\n"
        "You will be given retrieved excerpts from the CFA curriculum covering valuation, risk, and "
        "behavioral finance, plus a description of a stock and its key inputs.\n\n"
        "Produce a structured investment analysis with exactly four labeled sections:\n\n"
        "## VALUATION\n"
        "Apply DCF or relative valuation (whichever fits the inputs provided). State all assumptions "
        "explicitly. Show your step-by-step reasoning.\n\n"
        "## RISK ASSESSMENT\n"
        "Identify and quantify key risks using CAPM, beta, and CFA risk frameworks. Distinguish "
        "systematic from unsystematic risk where relevant.\n\n"
        "## BEHAVIORAL BIAS CHECK\n"
        "Flag any behavioral biases (anchoring, overconfidence, confirmation bias, recency bias, etc.) "
        "that could distort this analysis or the inputs provided.\n\n"
        "## RECOMMENDATION\n"
        "State Buy / Hold / Sell with a concise, evidence-based rationale that ties back to your "
        "valuation and risk findings. Every claim must be traceable to the provided CFA context."
    )

    user_prompt = (
        f"[STOCK / COMPANY INPUTS]\n{stock_description}\n\n"
        f"[CFA VALUATION CONTEXT]\n{_nodes_to_text(val_nodes)}\n\n"
        f"[CFA RISK CONTEXT]\n{_nodes_to_text(risk_nodes)}\n\n"
        f"[CFA BEHAVIORAL FINANCE CONTEXT]\n{_nodes_to_text(bias_nodes)}"
    )

    client = openai.OpenAI()
    log.info("Running AnalystZero analysis ...")
    completion = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    )
    print(f"\n{completion.choices[0].message.content}\n")

    if show_sources:
        for label, nodes in [("Valuation", val_nodes), ("Risk", risk_nodes), ("Behavioral Biases", bias_nodes)]:
            if nodes:
                print(f"--- {label} Sources ---")
                for i, n in enumerate(nodes, 1):
                    fname = n.node.metadata.get("file_name", "unknown")
                    print(f"  [{i}] {fname}")
                    if show_chunks:
                        print(f"      {n.node.text.strip()}\n")


def run_chat(index=None, storage_dir: str = STORAGE_DIR, show_sources: bool = False, show_chunks: bool = False, log_file=None):
    if index is None:
        index = load_index(storage_dir)
    chat_engine = index.as_chat_engine(chat_mode="condense_question", verbose=False)

    print("CFA RAG Chat — type 'exit' to quit\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_input:
            continue
        if log_file:
            log_file.write(f"You: {user_input}\n")
            log_file.flush()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        log.debug("Querying chat engine ...")
        response = chat_engine.chat(user_input)
        print(f"Bot: {response}\n")
        if show_sources:
            print_sources(response, show_chunks=show_chunks)


def main():
    parser = argparse.ArgumentParser(
        description="CFA RAG Query CLI — ask questions across 46 CFA study volumes"
    )
    parser.add_argument("--docs",    default=DOCS_DIR,    help="Folder of .txt files")
    parser.add_argument("--store",   default=STORAGE_DIR, help="FAISS index folder")
    parser.add_argument("--index",   action="store_true", help="(Re)build the index from docs/")
    parser.add_argument("--query",   type=str,            help="Single question to ask")
    parser.add_argument("--chat",    action="store_true", help="Interactive multi-turn chat")
    parser.add_argument("--analyze", type=str,            help="Stock/company inputs for a structured AnalystZero investment analysis")
    parser.add_argument("--sources", action="store_true", help="Print source document citations for each answer")
    parser.add_argument("--chunks",    action="store_true", help="Print retrieved chunk text alongside sources (implies --sources)")
    parser.add_argument("--top-books", type=int, default=3, metavar="N", help="Number of books to scope summarization to (default: 3)")
    parser.add_argument("--verbose",   action="store_true", help="Enable DEBUG-level logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.index and not args.query and not args.chat and not args.analyze:
        parser.print_help()
        return

    log_file, _ = _setup_session_log(LOGS_DIR)

    if not os.getenv("OPENAI_API_KEY"):
        log.error("OPENAI_API_KEY is not set. Add it to .env or export it.")
        return

    loaded_index = None

    if args.index:
        loaded_index = build_and_save_index(args.docs, args.store)

    if args.query:
        if not os.path.exists(args.store):
            log.error("No index found at %s. Run with --index first.", args.store)
            return
        engine = get_query_engine(index=loaded_index, storage_dir=args.store, top_k=args.top_books)
        log.info("Running query: %s", args.query)
        response = engine.query(args.query)
        print(f"\nAnswer: {response}\n")
        if args.sources or args.chunks:
            print_sources(response, show_chunks=args.chunks)

    if args.analyze:
        if not os.path.exists(args.store):
            log.error("No index found at %s. Run with --index first.", args.store)
            return
        run_analysis(args.analyze, index=loaded_index, storage_dir=args.store, show_sources=args.sources or args.chunks, show_chunks=args.chunks)

    if args.chat:
        if not os.path.exists(args.store):
            log.error("No index found at %s. Run with --index first.", args.store)
            return
        run_chat(index=loaded_index, storage_dir=args.store, show_sources=args.sources or args.chunks, show_chunks=args.chunks, log_file=log_file)


if __name__ == "__main__":
    main()
