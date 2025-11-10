import re
from langchain_core.documents import Document

def parse_schema_content(content: str, source: str) -> list[Document]:
    """Parse schema text or SQL DDL into structured per-table Documents."""
    docs = []
    db_match = re.search(r"Database:\s*(\w+)", content, re.IGNORECASE)
    db_name = db_match.group(1) if db_match else "default_db"

    # Detect SQL-based schema
    if "CREATE TABLE" in content.upper():
        # Split by CREATE TABLE blocks
        tables = re.split(r"(?i)CREATE TABLE\s+", content)
        for block in tables[1:]:
            lines = block.strip().splitlines()
            header = lines[0].strip().split("(")[0].strip()
            table_name = header.split()[0].strip().replace("`", "")
            columns = []
            types = []
            for line in lines[1:]:
                col_match = re.match(r"[\s`]*(\w+)[\s`]+(\w+)", line)
                if col_match:
                    columns.append(col_match.group(1))
                    types.append(col_match.group(2).upper())
            metadata = {
                "database": db_name,
                "table": table_name,
                "columns": columns,
                "types": types,
                "source": source
            }
            table_text = f"CREATE TABLE {table_name} (\n" + "\n".join(lines[1:]) + "\n)"
            docs.append(Document(page_content=table_text, metadata=metadata))

    else:
        # Handle human-readable text schema
        table_blocks = re.split(r"(?i)Table:\s*", content)
        for block in table_blocks[1:]:
            lines = block.strip().splitlines()
            table_name = lines[0].strip()
            columns, types = [], []
            for line in lines:
                col_match = re.match(r"[-•]\s*(\w+)\s*\((\w+)\)", line)
                if col_match:
                    columns.append(col_match.group(1))
                    types.append(col_match.group(2))
            metadata = {
                "database": db_name,
                "table": table_name,
                "columns": columns,
                "types": types,
                "source": source
            }
            docs.append(Document(page_content="\n".join(lines), metadata=metadata))

    return docs
