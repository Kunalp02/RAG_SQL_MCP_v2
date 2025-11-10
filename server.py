from fastmcp import FastMCP
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, HumanInTheLoopMiddleware
from rag_engine.rag_tools import (
    ingest_schema,
    ingest_document,
    semantic_search,
    reset_collection,
    chroma_db_info,
)
from rag_engine.db_tools import get_sql_toolkit_for_db, detect_db_from_query
from rag_engine.config import llm, retriever as schema_retriever
from rag_engine.prompts import SYSTEM_PROMPT, SQL_PROMPT
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from pprint import pprint
import asyncio, sys

mcp = FastMCP("RAG + SQL Generator Server")


@dynamic_prompt
def intent_based_prompt(request: ModelRequest) -> str:
    """Choose prompt dynamically based on intent (SQL vs general)."""
    user_query = request.messages[-1].content if request.messages else ""
    sql_keywords = ["query", "database", "table", "sql", "select", "insert", "update", "delete"]
    is_sql_intent = any(kw in user_query.lower() for kw in sql_keywords)

    relevant_schemas = schema_retriever.invoke(user_query)
    context = "\n".join([doc.page_content for doc in relevant_schemas])

    if is_sql_intent:
        return SQL_PROMPT.format(dialect="SQLite", top_k=5, context=context, question=user_query)
    return SYSTEM_PROMPT


agent = create_agent(
    model=llm,
    tools=[ingest_schema, ingest_document, semantic_search, reset_collection, chroma_db_info],
    middleware=[
        intent_based_prompt,        
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        HumanInTheLoopMiddleware(interrupt_on={"sql_db_query": True}),
    ],
)


@mcp.tool
def query_agent(user_query: str) -> dict:
    """Analyze or generate SQL intelligently."""
    result = agent.invoke({"messages": [{"role": "user", "content": user_query}]})
    print("Agent invocation result:", result)
    response = result["messages"][-1].content
    tool_calls = [m for m in result["messages"] if hasattr(m, "tool_calls") and m.tool_calls]
    pprint(response)
    if tool_calls:
        print("Tool calls made:")
        pprint(tool_calls)
    return {"response": response, "tool_calls": tool_calls}


@mcp.tool
def execute_sql(sql_query: str, db_name: str = None) -> dict:
    """Execute SQL query dynamically using the correct database."""
    try:
        db_name = db_name or detect_db_from_query(sql_query)
        sql_tools = get_sql_toolkit_for_db(db_name)
        sql_query_tool = next(t for t in sql_tools if t.name == "sql_db_query")
        result = sql_query_tool.invoke({"query": sql_query})
        return {"status": "success", "database": db_name, "data": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    print("🚀 Starting RAG + SQL Generator MCP Server on port 8000 ...")
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    mcp.run(transport="http", port=8000)
