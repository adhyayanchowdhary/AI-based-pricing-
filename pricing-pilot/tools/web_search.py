"""
tools/web_search.py

Web search tool used by the Research Agent to find competitor pricing,
market trends, and other public information.

Uses SerpAPI when SERPAPI_API_KEY is configured, and otherwise falls back
to a lightweight DuckDuckGo HTML scrape via requests + BeautifulSoup — no
API key required for the fallback. This returns ranked text snippets for
the agent to reason over directly. No embeddings, no vector store, no RAG.
"""

from __future__ import annotations

import logging

import requests
from bs4 import BeautifulSoup
from crewai.tools import tool

from config import get_settings

logger = logging.getLogger(__name__)

_DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
_SERPAPI_URL = "https://serpapi.com/search"
_USER_AGENT = "Mozilla/5.0 (compatible; PricePilotResearchBot/1.0)"

# A search result: (title, snippet, source_url)
SearchResult = tuple[str, str, str]


def _search_via_serpapi(query: str, api_key: str, max_results: int, timeout: int) -> list[SearchResult]:
    """Query SerpAPI's Google engine and return the top organic results."""
    params = {"q": query, "api_key": api_key, "engine": "google", "num": max_results}
    response = requests.get(_SERPAPI_URL, params=params, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    results: list[SearchResult] = []
    for item in data.get("organic_results", [])[:max_results]:
        title = str(item.get("title", "")).strip()
        snippet = str(item.get("snippet", "")).strip()
        link = str(item.get("link", "")).strip()
        if title:
            results.append((title, snippet, link))
    return results


def _search_via_duckduckgo(query: str, max_results: int, timeout: int) -> list[SearchResult]:
    """Scrape DuckDuckGo's no-JS HTML results page (no API key required)."""
    response = requests.post(
        _DUCKDUCKGO_HTML_URL,
        data={"q": query},
        headers={"User-Agent": _USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    results: list[SearchResult] = []
    for result_div in soup.select("div.result")[:max_results]:
        title_tag = result_div.select_one("a.result__a")
        snippet_tag = result_div.select_one(".result__snippet")
        if not title_tag:
            continue
        title = title_tag.get_text(strip=True)
        link = title_tag.get("href", "") or ""
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        if title:
            results.append((title, snippet, str(link)))
    return results


def _format_results(results: list[SearchResult]) -> str:
    """Render results as a numbered, readable text block for the agent's context."""
    if not results:
        return "No web results found for this query. Rely on general industry knowledge instead."

    lines = []
    for index, (title, snippet, link) in enumerate(results, start=1):
        lines.append(f"{index}. {title}\n   {snippet}\n   Source: {link}")
    return "\n".join(lines)


@tool("Web Search")
def search_web(query: str) -> str:
    """Search the public web for pricing strategy research.

    Use this to find competitor names, competitor pricing/plans, industry
    trends, and customer segment information. Pass one specific, focused
    query per call (e.g., "Acme Corp pricing plans" or "CRM software
    pricing trends 2026"). Returns a ranked list of result titles,
    snippets, and source links.
    """
    settings = get_settings()
    try:
        if settings.serpapi_api_key:
            results = _search_via_serpapi(
                query, settings.serpapi_api_key, settings.max_search_results, settings.request_timeout_seconds
            )
        else:
            results = _search_via_duckduckgo(query, settings.max_search_results, settings.request_timeout_seconds)
    except requests.RequestException as exc:
        logger.warning("Web search failed for query %r: %s", query, exc)
        return f"Web search temporarily unavailable ({exc}). Rely on general industry knowledge for this query."

    return _format_results(results)
