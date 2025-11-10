from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

PERSIST_DIR = "./chroma_rag_sql_db"
DB_PATH = r"C:\\Kunal\\FASTAPI_AI\\MCPv2\\rag_sql\\app_data.db"

# Embedding & Model Config
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest",
    base_url="http://localhost:11434"
)

llm = ChatOllama(
    model="qwen3:1.7b",
    base_url="http://localhost:11434",
    temperature=0.3
)

# Shared Vectorstore
vectorstore = Chroma(
    collection_name="schema_docs",
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
