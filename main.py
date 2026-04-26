import argparse
import logging
import os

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


def build_and_save_index(docs_dir: str, storage_dir: str):
    import faiss
    from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext
    from llama_index.vector_stores.faiss import FaissVectorStore

    Settings.chunk_size = 1000
    Settings.chunk_overlap = 50

    log.info("Loading documents from %s ...", docs_dir)
    documents = SimpleDirectoryReader(
        input_dir=docs_dir,
        required_exts=[".txt"],
        raise_on_error=True,
    ).load_data()
    log.info("Loaded %d document sections.", len(documents))

    faiss_index = faiss.IndexFlatL2(EMBED_DIM)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    log.info("Building vector index (this may take several minutes) ...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )

    os.makedirs(storage_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=storage_dir)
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


def get_query_engine(index=None, storage_dir: str = STORAGE_DIR):
    from llama_index.core import SummaryIndex
    from llama_index.core.query_engine import RouterQueryEngine
    from llama_index.core.selectors import PydanticSingleSelector
    from llama_index.core.tools import QueryEngineTool

    if index is None:
        index = load_index(storage_dir)

    # Rebuild SummaryIndex from persisted docstore nodes — no API calls, instant
    nodes = list(index.storage_context.docstore.docs.values())
    log.info("Building summary index from %d nodes ...", len(nodes))
    summary_index = SummaryIndex(nodes)

    summary_tool = QueryEngineTool.from_defaults(
        query_engine=summary_index.as_query_engine(
            response_mode="tree_summarize",
            use_async=False,
        ),
        description=(
            "Useful for summarization questions about the CFA material, "
            "e.g. 'summarize key portfolio management concepts'"
        ),
    )
    vector_tool = QueryEngineTool.from_defaults(
        query_engine=index.as_query_engine(similarity_top_k=5),
        description=(
            "Useful for retrieving specific facts, formulas, or definitions "
            "from the CFA material, e.g. 'what is the Macaulay duration formula?'"
        ),
    )

    query_engine = RouterQueryEngine(
        selector=PydanticSingleSelector.from_defaults(),
        query_engine_tools=[summary_tool, vector_tool],
    )
    log.info("Router query engine ready (summary + vector).")
    log.warning(
        "Summarization questions route to SummaryIndex and process all %d chunks "
        "through gpt-4o — this can take several minutes and consume significant API credits.",
        len(nodes),
    )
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


def run_chat(index=None, storage_dir: str = STORAGE_DIR, show_chunks: bool = False):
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
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        log.debug("Querying chat engine ...")
        response = chat_engine.chat(user_input)
        print(f"Bot: {response}\n")
        print_sources(response, show_chunks=show_chunks)


def main():
    parser = argparse.ArgumentParser(
        description="CFA RAG Query CLI — ask questions across 82 CFA study volumes"
    )
    parser.add_argument("--docs",    default=DOCS_DIR,    help="Folder of .txt files")
    parser.add_argument("--store",   default=STORAGE_DIR, help="FAISS index folder")
    parser.add_argument("--index",   action="store_true", help="(Re)build the index from docs/")
    parser.add_argument("--query",   type=str,            help="Single question to ask")
    parser.add_argument("--chat",    action="store_true", help="Interactive multi-turn chat")
    parser.add_argument("--chunks",  action="store_true", help="Print retrieved chunk text alongside sources")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG-level logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.index and not args.query and not args.chat:
        parser.print_help()
        return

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
        engine = get_query_engine(index=loaded_index, storage_dir=args.store)
        log.info("Running query: %s", args.query)
        response = engine.query(args.query)
        print(f"\nAnswer: {response}\n")
        print_sources(response, show_chunks=args.chunks)

    if args.chat:
        if not os.path.exists(args.store):
            log.error("No index found at %s. Run with --index first.", args.store)
            return
        run_chat(index=loaded_index, storage_dir=args.store, show_chunks=args.chunks)


if __name__ == "__main__":
    main()
