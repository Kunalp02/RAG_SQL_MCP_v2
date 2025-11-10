from langchain.tools import tool
import os, re
from datetime import datetime
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredExcelLoader, CSVLoader
)
from chromadb import PersistentClient
from .config import vectorstore, PERSIST_DIR

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


# ─────────────────────────────────────────────
# 🧩 Parse schema files
# ─────────────────────────────────────────────
def parse_schema_content(content: str, source: str) -> list[Document]:
    """Parse schema text (SQL or human-readable) into structured Documents."""
    docs = []

    db_match = re.search(r"Database:\s*([\w_]+)", content, re.IGNORECASE)
    db_name = (
        db_match.group(1)
        if db_match
        else os.path.splitext(os.path.basename(source))[0].replace("_schema", "")
    )

    # SQL CREATE TABLE style
    if "CREATE TABLE" in content.upper():
        tables = re.split(r"(?i)CREATE TABLE\s+", content)
        for block in tables[1:]:
            lines = block.strip().splitlines()
            if not lines:
                continue

            table_name = lines[0].split("(")[0].strip().replace("`", "")
            columns, types = [], []

            for line in lines[1:]:
                col_match = re.match(r"[\s`]*(\w+)[\s`]+(\w+)", line)
                if col_match:
                    columns.append(col_match.group(1))
                    types.append(col_match.group(2).upper())

            metadata = {
                "database": db_name,
                "table": table_name,
                "columns": ", ".join(columns),
                "types": ", ".join(types),
                "source": os.path.basename(source),
                "collection": "schema_docs",
                "ingested_at": datetime.now().isoformat(),
            }
            table_text = f"CREATE TABLE {table_name} (\n" + "\n".join(lines[1:]) + "\n)"
            docs.append(Document(page_content=table_text, metadata=metadata))
    else:
        # Human-readable table format
        table_blocks = re.split(r"(?i)Table:\s*", content)
        for block in table_blocks[1:]:
            lines = block.strip().splitlines()
            if not lines:
                continue
            table_name = lines[0].strip()
            columns, types = [], []
            for line in lines:
                col_match = re.match(r"[-•]\s*(\w+)\s*\((\w+)\)", line)
                if col_match:
                    columns.append(col_match.group(1))
                    types.append(col_match.group(2).upper())

            metadata = {
                "database": db_name,
                "table": table_name,
                "columns": ", ".join(columns),
                "types": ", ".join(types),
                "source": os.path.basename(source),
                "collection": "schema_docs",
                "ingested_at": datetime.now().isoformat(),
            }
            docs.append(Document(page_content="\n".join(lines), metadata=metadata))
    return docs


# ─────────────────────────────────────────────
# 🧠 Ingest Schema
# ─────────────────────────────────────────────
@tool
def ingest_schema(path: str) -> str:
    """Load and embed schema files (SQL or text) into Chroma."""
    all_docs = []
    if os.path.isdir(path):
        schema_files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if f.lower().endswith((".sql", ".txt"))
        ]
    elif os.path.isfile(path):
        schema_files = [path]
    else:
        return f"❌ Invalid path: {path}"

    for file_path in schema_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            docs = parse_schema_content(content, file_path)
            all_docs.extend(docs)
            print(f"📄 Parsed {len(docs)} tables from {os.path.basename(file_path)}")
        except Exception as e:
            print(f"⚠️ Failed to parse {file_path}: {e}")

    if not all_docs:
        return "⚠️ No valid tables found."
    vectorstore.add_documents(all_docs)
    return f"✅ Ingested {len(all_docs)} tables."


# ─────────────────────────────────────────────
# 📄 Ingest Documents
# ─────────────────────────────────────────────
@tool
def ingest_document(path: str, collection: str = "documents") -> str:
    """Ingest a document (PDF, TXT, CSV, XLSX) into Chroma for semantic retrieval."""
    if not os.path.exists(path):
        return f"❌ File not found: {path}"

    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(path)
    elif ext == ".txt":
        loader = TextLoader(path, encoding="utf-8")
    elif ext == ".csv":
        loader = CSVLoader(path)
    elif ext in [".xls", ".xlsx"]:
        loader = UnstructuredExcelLoader(path)
    else:
        return f"⚠️ Unsupported file type: {ext}"

    docs = loader.load()
    for doc in docs:
        doc.metadata.update({"source": os.path.basename(path), "collection": collection})

    chunks = splitter.split_documents(docs)
    vectorstore.add_documents(chunks)
    return f"✅ Ingested {len(chunks)} chunks from {os.path.basename(path)}."


# ─────────────────────────────────────────────
# 🔎 Semantic Search (Fixed)
# ─────────────────────────────────────────────
@tool
def semantic_search(query: str, k: int = 5, collection: str = None) -> dict:
    """Perform semantic search over all Chroma collections."""
    client = PersistentClient(path=PERSIST_DIR)
    results = []

    if collection:
        res = vectorstore.similarity_search_with_score(query, k=k)
        results.extend([(collection, doc, score) for doc, score in res])
    else:
        for c in client.list_collections():
            vs = vectorstore.__class__(
                collection_name=c.name,
                embedding_function=vectorstore._embedding_function,
                persist_directory=PERSIST_DIR,
            )
            res = vs.similarity_search_with_score(query, k=k)
            results.extend([(c.name, doc, score) for doc, score in res])

    # Sort and slice
    results.sort(key=lambda x: x[2])
    results = results[:k]

    clean_results = []
    for item in results:
        if len(item) == 3:
            collection, doc, score = item
        elif len(item) == 2:
            doc, score = item
            collection = doc.metadata.get("collection", "default")
        else:
            continue
        clean_results.append({
            "collection": collection,
            "content": doc.page_content,
            "score": float(score),
        })
    return {"query": query, "results": clean_results}


# ─────────────────────────────────────────────
# ⚙️ Admin Tools
# ─────────────────────────────────────────────
@tool
def reset_collection() -> str:
    """Delete and reinitialize the Chroma collection."""
    from langchain_chroma import Chroma
    try:
        vectorstore._client.delete_collection("schema_docs")
    except Exception as e:
        print(f"⚠️ Warning: {e}")

    globals()["vectorstore"] = Chroma(
        collection_name="schema_docs",
        embedding_function=vectorstore._embedding_function,
        persist_directory=PERSIST_DIR,
    )
    return "✅ Schema collection reset."


@tool
def chroma_db_info() -> dict:
    """Return metadata and stats for all Chroma collections."""
    client = PersistentClient(path=PERSIST_DIR)
    info = []
    for c in client.list_collections():
        try:
            count = c.count()
        except Exception:
            count = "N/A"
        info.append({"name": c.name, "count": count})
    return {"collections": info, "path": PERSIST_DIR}
