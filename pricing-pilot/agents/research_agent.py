"""
agents/research_agent.py

Defines the Research Agent: a CrewAI agent that gathers structured market
research (company summary, competitors, competitor pricing, trends,
segments, opportunities, risks) using the Web Search tool. The Research
Agent never recommends a price — that is explicitly out of scope and is
enforced both in the prompt and by the downstream schema it must fill in.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from crewai import Agent, LLM, Task
from pydantic import ValidationError

from config import RESEARCH_PROMPT_FILE, get_settings
from models.schemas import ResearchOutput
from tools.web_search import search_web

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_prompt_template() -> str:
    """Read the research prompt template from disk."""
    prompt_path = _PROJECT_ROOT / RESEARCH_PROMPT_FILE
    return prompt_path.read_text(encoding="utf-8")


def _build_pdf_context(pdf_text: str | None) -> str:
    """Build the optional 'uploaded document' section injected into the prompt."""
    if not pdf_text or not pdf_text.strip():
        return "No additional document was provided by the user."
    return (
        "ADDITIONAL CONTEXT FROM AN UPLOADED DOCUMENT (use this alongside web "
        "search, and prefer it when it conflicts with generic web results):\n"
        f"{pdf_text.strip()}"
    )


def build_research_agent() -> Agent:
    """Construct the CrewAI Research Agent."""
    settings = get_settings()
    llm = LLM(model=settings.openai_model_name, api_key=settings.openai_api_key)

    return Agent(
        role="Market Research Analyst",
        goal=(
            "Gather accurate, well-organized market research to support a pricing "
            "decision, without ever recommending a price."
        ),
        backstory=(
            "You are a meticulous research analyst at a top-tier strategy consulting "
            "firm. You have profiled companies and mapped competitive landscapes "
            "across dozens of industries. You know your role ends at research and "
            "synthesis — pricing judgment belongs to the Strategy Consultant, never to you."
        ),
        tools=[search_web],
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def build_research_task(agent: Agent, company_name: str, product_name: str, country: str, pdf_text: str | None) -> Task:
    """Construct the Research Agent's task, with the prompt filled in for this company."""
    prompt_template = _load_prompt_template()
    description = prompt_template.format(
        company_name=company_name,
        product_name=product_name,
        country=country,
        pdf_context=_build_pdf_context(pdf_text),
    )

    return Task(
        description=description,
        expected_output=(
            "A single valid JSON object matching the ResearchOutput schema "
            "(company_summary, competitors, competitor_prices, market_trends, "
            "customer_segments, opportunities, risks), with no markdown or extra text."
        ),
        agent=agent,
    )


def _extract_json_object(text: str) -> str:
    """Extract the outermost {...} JSON object from raw agent output.

    Models occasionally wrap JSON in markdown fences or add stray text despite
    instructions not to; this pulls out the JSON object defensively rather
    than failing on the first unexpected character.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("The Research Agent's output did not contain a JSON object.")
    return match.group(0)


def parse_research_output(raw_output: str) -> ResearchOutput:
    """Parse and validate the Research Agent's raw text output into a ResearchOutput.

    Raises:
        ValueError: if the output is not valid JSON or does not match the schema.
    """
    json_text = _extract_json_object(raw_output)

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Research Agent returned invalid JSON: {exc}") from exc

    try:
        return ResearchOutput.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Research Agent output did not match the expected schema: {exc}") from exc
