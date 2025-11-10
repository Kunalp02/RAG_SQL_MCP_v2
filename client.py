import streamlit as st
import asyncio
import pandas as pd
import re
from fastmcp import Client

# ----------------------------------
# ✅ MCP Configuration
# ----------------------------------
MCP_URL = "http://127.0.0.1:8000/mcp"
client = Client(MCP_URL)

# ----------------------------------
# 🧠 Streamlit Setup
# ----------------------------------
st.set_page_config(page_title="RAG + SQL Generator", page_icon="🧠", layout="wide")
st.title("🧠 RAG + SQL Generator")
st.caption(f"Connected to backend: `{MCP_URL}`")

# ----------------------------------
# 🧱 Session State
# ----------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ----------------------------------
# 🧩 Async Helper
# ----------------------------------
async def call_tool(tool: str, params: dict):
    async with client:
        return await client.call_tool(tool, params)


# ----------------------------------
# 💬 Input UI
# ----------------------------------
query = st.text_area("💬 Ask your SQL or schema question:", height=100)
col1, col2 = st.columns([3, 1])
run_btn = col1.button("🚀 Generate SQL", use_container_width=True)
clear_btn = col2.button("🧹 Clear", use_container_width=True)

if clear_btn:
    st.session_state.chat_history = []
    st.rerun()


# ----------------------------------
# 🧠 Query Handling
# ----------------------------------
if run_btn and query.strip():
    with st.spinner("🧩 Processing your query..."):
        try:
            res = asyncio.run(call_tool("query_agent", {"user_query": query}))
            data = res.data
            reply = data.get("response") or "No direct response. Check tool output below."
            tool_calls = data.get("tool_calls", [])

            # Extract SQL query if present
            sql_match = re.search(r"(?i)(SELECT|INSERT|UPDATE|DELETE)[\s\S]+?;", reply)
            sql_query = sql_match.group(0).strip() if sql_match else None

            st.session_state.chat_history.append({
                "user": query,
                "reply": reply,
                "sql": sql_query,
                "tool_calls": tool_calls,
                "results": None,
                "executed": False,
                "error": None,
            })
        except Exception as e:
            st.session_state.chat_history.append({"user": query, "error": str(e)})


# ----------------------------------
# 💬 Display Conversation
# ----------------------------------
for i, chat in enumerate(st.session_state.chat_history):
    st.chat_message("user").markdown(chat["user"])

    with st.chat_message("assistant"):
        if chat.get("error"):
            st.error(chat["error"])
            continue

        st.markdown(chat["reply"])

        if tool_calls:
            st.markdown("#### 🛠️ Tool Calls")
            for t in tool_calls:
                st.json(t)

            # Extract semantic search output if available
            for t in tool_calls:
                if t.get("name") == "semantic_search":
                    args = t.get("args", {})
                    st.info(f"Semantic search executed for: `{args.get('query')}`")
                    if "results" in data:
                        results = data["results"]
                        for r in results:
                            st.markdown(f"- **{r['collection']}** → {r['content'][:200]}...")


        if chat.get("sql"):
            st.markdown("#### 🧮 Generated SQL Query")
            st.code(chat["sql"], language="sql")

            if not chat["executed"]:
                if st.button("▶️ Execute", key=f"exec_{i}"):
                    with st.spinner("Executing query..."):
                        try:
                            resp = asyncio.run(call_tool("execute_sql", {"sql_query": chat["sql"]}))
                            result_data = resp.data

                            chat["results"] = result_data
                            chat["executed"] = True
                            st.rerun()
                        except Exception as e:
                            chat["error"] = str(e)
                            chat["executed"] = True
                            st.rerun()

        if chat.get("executed"):
            res = chat.get("results")
            if not res or res.get("status") == "error":
                st.error(res.get("message", "Query failed"))
            else:
                data = res.get("data")
                df = pd.DataFrame()  # fallback

                if isinstance(data, list):
                    df = pd.DataFrame(data)
                elif isinstance(data, str):
                    # Parse table-like output from LangChain
                    lines = [l.strip() for l in data.splitlines() if l.strip()]
                    if len(lines) > 1:
                        cols = [c.strip() for c in lines[0].split("|") if c.strip()]
                        rows = [[c.strip() for c in row.split("|") if c.strip()] for row in lines[1:]]
                        df = pd.DataFrame(rows, columns=cols)
                    else:
                        df = pd.DataFrame({"Result": [data]})

                st.success(f"✅ Query executed successfully ({len(df)} rows)")
                st.dataframe(df, use_container_width=True, height=400)

st.divider()
st.caption("⚙️ Powered by FastMCP + LangChain SQL Toolkit + Ollama + Streamlit 🚀")
