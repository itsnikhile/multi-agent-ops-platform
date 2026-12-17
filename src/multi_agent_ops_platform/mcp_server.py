"""MCP server exposing the read only tools.

Write actions are deliberately not exposed here. Creating a ticket or
saving a report requires the human approval step in the graph, so they
stay behind that gate instead of being callable by any MCP client.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .config import Settings
from .corpus import load_corpus
from .orchestrator import plan_task
from .retrieval import HybridIndex
from .tools import query_database, search_documents

settings = Settings.from_env()
index = HybridIndex(load_corpus(settings.docs_dir))
mcp = FastMCP("multi-agent-ops-platform")


@mcp.tool()
def search_documents_tool(query: str, top_k: int = 4) -> dict:
    """Search the operations document corpus with hybrid retrieval."""
    return search_documents(index, query, top_k=top_k)


@mcp.tool()
def query_database_tool(sql: str) -> list[dict]:
    """Run one read only SELECT query against the sample database."""
    return query_database(settings.db_path, sql)


@mcp.tool()
def plan_task_tool(task: str) -> dict:
    """Show the supervisor plan for a task without running any worker."""
    return plan_task(task)


@mcp.tool()
def platform_stats() -> dict:
    """Report corpus size, workers, and available tools."""
    return {"passages": len(index.passages),
            "sources": sorted({p.source_id for p in index.passages}),
            "workers": ["research", "data", "analysis", "writer",
                        "reviewer"],
            "tools": ["search_documents_tool", "query_database_tool",
                      "plan_task_tool", "platform_stats"]}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
