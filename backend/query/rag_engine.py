"""
RAG Engine — orchestrates the full query-processing pipeline.

Flow:
  query → embed → top-K retrieval → sufficiency check
    → [auto-ingest + retry if insufficient]
    → prompt builder → LLM → structured response
"""
import logging
import re
from typing import Any

from backend.query.retriever import retrieve
from backend.query.sufficiency_checker import check_sufficiency
from backend.query.prompt_builder import build_prompt
from backend.query.llm_client import generate

logger = logging.getLogger(__name__)


def _deduplicate_repos(results: list[dict]) -> list[dict]:
    """Keep the best (lowest distance) chunk per repo."""
    seen: dict[str, dict] = {}
    for r in results:
        fn = r["metadata"].get("full_name", "")
        if fn not in seen or r["distance"] < seen[fn]["distance"]:
            seen[fn] = r
    return sorted(seen.values(), key=lambda x: x["distance"])


def _parse_recommendations(llm_text: str, results: list[dict]) -> list[dict[str, Any]]:
    """
    Build a structured recommendations list from deduplicated retrieval results.
    The LLM explanation is included as a whole; individual repos carry their metadata.
    """
    unique_repos = _deduplicate_repos(results)[:8]
    recs = []
    for r in unique_repos:
        meta = r["metadata"]
        recs.append({
            "full_name": meta.get("full_name", ""),
            "name": meta.get("name", ""),
            "description": meta.get("description", ""),
            "url": meta.get("url", ""),
            "stars": meta.get("stars", 0),
            "language": meta.get("language", "Unknown"),
            "topics": [t for t in meta.get("topics", "").split(",") if t],
            "relevance_score": round(1 - r["distance"], 3),
        })
    return recs


class RagEngine:
    """Stateless RAG orchestrator — instantiate once and reuse."""

    def query(
        self,
        query: str,
        language: str | None = None,
        topics: list[str] | None = None,
        n_results: int = 20,
    ) -> dict[str, Any]:
        """
        Run the full RAG pipeline for a user query.

        Returns:
            {
                "query": str,
                "recommendations": List[repo dicts],
                "explanation": str (LLM output),
                "source": "vector_db" | "auto_ingestion",
                "result_count": int,
            }
        """
        logger.info(f"RAG query: '{query}'")

        # Step 1 — Retrieve from vector DB
        results = retrieve(query, n_results=n_results, language=language, topics=topics)

        # Step 2 — Sufficiency check
        sufficient, reason = check_sufficiency(results)
        source = "vector_db"

        if not sufficient:
            logger.info(f"Insufficient results ({reason}) — triggering auto-ingestion")
            from backend.query.auto_ingestion import auto_ingest_and_retry
            results = auto_ingest_and_retry(query, language=language, topics=topics)
            source = "auto_ingestion"

            # Re-check after ingestion
            sufficient, reason = check_sufficiency(results)
            if not sufficient:
                logger.warning(f"Still insufficient after auto-ingestion: {reason}")

        # Step 3 — Build prompt and call LLM
        if results:
            system_prompt, user_message = build_prompt(query, results)
            explanation = generate(system_prompt, user_message)
        else:
            explanation = (
                "No relevant repositories were found for your query. "
                "Try rephrasing with more specific technical terms, "
                "or trigger a manual database refresh from the Dashboard."
            )

        # Step 4 — Structure the response
        recommendations = _parse_recommendations(explanation, results) if results else []

        return {
            "query": query,
            "recommendations": recommendations,
            "explanation": explanation,
            "source": source,
            "result_count": len(results),
        }


# Module-level singleton
_engine: RagEngine | None = None


def get_rag_engine() -> RagEngine:
    global _engine
    if _engine is None:
        _engine = RagEngine()
    return _engine
