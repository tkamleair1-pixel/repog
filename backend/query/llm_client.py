"""
LLM Client — Supports both Ollama (local Mistral) and Google Gemini API.
"""
import logging
import time
from typing import Any
import requests

from backend.config import settings

logger = logging.getLogger(__name__)


def _get_ollama_response(system_prompt: str, user_message: str) -> str:
    """
    Generate a response from Ollama's Mistral model.
    """
    combined = f"{system_prompt}\n\n{user_message}"
    
    try:
        response = requests.post(
            f"{settings.ollama_api_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": combined,
                "temperature": 0.4,
                "top_p": 0.95,
                "num_predict": 2048,
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except Exception as e:
        logger.error(f"Ollama request failed: {e}")
        raise


def _get_gemini_client():
    import google.generativeai as genai
    genai.configure(api_key=settings.gemini_api_key)
    return genai.GenerativeModel(
        model_name=settings.gemini_model,
        generation_config={
            "temperature": 0.4,
            "top_p": 0.95,
            "max_output_tokens": 2048,
        },
    )


def generate(
    system_prompt: str,
    user_message: str,
    max_retries: int = 3,
) -> str:
    """
    Generate a response from LLM (Ollama Mistral or Gemini).
    Tries Ollama first if enabled, falls back to Gemini, then to plain text summary.

    Returns:
        Generated text string.
    """
    # Try Ollama first if enabled
    if settings.ollama_enabled:
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Attempting Ollama ({settings.ollama_model}) - attempt {attempt}/{max_retries}")
                return _get_ollama_response(system_prompt, user_message)
            except Exception as e:
                logger.warning(f"Ollama attempt {attempt}/{max_retries} failed: {e}")
                if attempt < max_retries:
                    time.sleep(1)
        logger.warning("All Ollama attempts exhausted — falling back to Gemini")
    
    # Fall back to Gemini
    if not settings.gemini_api_key:
        logger.warning("GEMINI_API_KEY not set and Ollama unavailable — returning raw context summary")
        return _fallback_summary(user_message)

    combined = f"{system_prompt}\n\n{user_message}"
    delay = 2.0

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Attempting Gemini ({settings.gemini_model}) - attempt {attempt}/{max_retries}")
            model = _get_gemini_client()
            response = model.generate_content(combined)
            return response.text
        except Exception as e:
            err = str(e)
            logger.warning(f"Gemini attempt {attempt}/{max_retries} failed: {err}")
            
            # Immediately fall back on quota limit (429) errors to prevent browser request hangs
            if "429" in err or "quota" in err.lower() or "resourceexhausted" in err.lower():
                logger.error("Gemini API quota exceeded (429) — immediately falling back to local database summary")
                return _fallback_summary(user_message)
                
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2
            else:
                logger.error("All Gemini retries exhausted — falling back")
                return _fallback_summary(user_message)

    return _fallback_summary(user_message)


def _fallback_summary(user_message: str) -> str:
    """Return a basic text summary when Gemini is unavailable."""
    lines = user_message.split("\n")
    repo_lines = [l for l in lines if l.startswith("Name:") or l.startswith("URL:") or l.startswith("Description:")]
    summary = "Here are the most relevant repositories found:\n\n" + "\n".join(repo_lines[:30])
    return summary
