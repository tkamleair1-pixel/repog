"""
Prompt builder — formats retrieved chunks into a structured LLM prompt.
"""
from typing import Any


SYSTEM_PROMPT = """You are RepoGenius, an expert GitHub repository recommendation assistant.
Your job is to analyze the retrieved repository context and recommend the most relevant
open-source repositories for the user's needs.

For each recommended repository, provide:
- Repository name and a direct GitHub link
- A concise explanation of why it matches the user's query
- Key features or use cases
- Programming language and star count if available

Keep your response structured, helpful, and developer-friendly.
If the context has multiple relevant repos, rank them by relevance.
If none are truly relevant, say so honestly and suggest query refinements.
"""


def build_prompt(query: str, results: list[dict[str, Any]]) -> tuple[str, str]:
    """
    Build system prompt and user message for the LLM.

    Args:
        query: The original user query.
        results: List of { text, metadata, distance } from the retriever.

    Returns:
        (system_prompt, user_message) tuple.
    """
    # Deduplicate by repo full_name, keep best (lowest distance) chunk per repo
    seen: dict[str, dict] = {}
    for r in results:
        fn = r["metadata"].get("full_name", "")
        if fn not in seen or r["distance"] < seen[fn]["distance"]:
            seen[fn] = r

    top_repos = sorted(seen.values(), key=lambda x: x["distance"])[:8]

    context_blocks = []
    for i, repo in enumerate(top_repos, 1):
        meta = repo["metadata"]
        block = (
            f"[Repo {i}]\n"
            f"Name: {meta.get('full_name', 'Unknown')}\n"
            f"URL: {meta.get('url', '')}\n"
            f"Stars: {meta.get('stars', 0):,}\n"
            f"Language: {meta.get('language', 'Unknown')}\n"
            f"Topics: {meta.get('topics', '')}\n"
            f"Description: {meta.get('description', '')}\n"
            f"Relevant excerpt:\n{repo['text'][:600]}\n"
        )
        context_blocks.append(block)

    context = "\n---\n".join(context_blocks)

    user_message = (
        f"User Query: {query}\n\n"
        f"Retrieved Repository Context:\n\n"
        f"{context}\n\n"
        f"Based on the context above, recommend the most relevant repositories "
        f"for the user's query. Format your response with clear sections per repo."
    )

    return SYSTEM_PROMPT, user_message
