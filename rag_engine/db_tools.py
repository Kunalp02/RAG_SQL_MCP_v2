import os
import json
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from .config import llm, vectorstore

# Path to registry mapping DB names to file paths
REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "db_registry.json")


def load_db_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


DB_REGISTRY = load_db_registry()


def get_sql_toolkit_for_db(db_name: str):
    """Get a SQL toolkit for a specific registered database."""
    if db_name not in DB_REGISTRY:
        raise ValueError(f"Database '{db_name}' not found in registry.json")

    db_path = DB_REGISTRY[db_name]
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    return toolkit.get_tools()


def detect_db_from_query(query: str) -> str:
    """Heuristic detection: find the most relevant database for the SQL query."""
    matches = vectorstore.similarity_search(query, k=1)
    if matches:
        return matches[0].metadata.get("database", "default_db")
    return "default_db"
