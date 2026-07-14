"""
agents/strategy_agent.py

Defines the Strategy Consultant: a CrewAI agent that synthesizes the
Research Agent's output and the Pricing Engine's deterministic numbers into
an executive-facing recommendation.

The Strategy Consultant is given no tools — it must reason strictly from
the research and pricing data it is handed. It is explicitly forbidden (in
the prompt, and re-validated here in code) from inventing a price that
doesn't already exist in the Pricing Engine's output.
"""

from __future__ import annotations

import json
import re
from math import isclose
from pathlib import Path

from crewai import Agent, LLM, Task
from pydantic import ValidationError

from config import STRATEGY_PROMPT_FILE, get_settings
from models.schemas import PricingResult, ResearchOutput, StrategyOutput

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PRICE_MATCH_TOLERANCE = 0.01


def _load_prompt_template() -> str:
    """Read the strategy prompt template from disk."""
    prompt_path = _PROJECT_ROOT / STRATEGY_PROMPT_FILE
    return prompt_path.read_text(encoding="utf-8")


def build_strategy_agent() -> Agent:
    """Construct the CrewAI Strategy Consultant agent."""
    settings = get_settings()
    llm = LLM(model=settings.openai_model_name, api_key=settings.openai_api_key)

    return Agent(
        role="Pricing Strategy Consultant",
        goal=(
            "Turn market research and deterministic pricing math into a clear, "
            "confident executive pricing recommendation, using only numbers that "
            "already exist in the pricing engine's output."
        ),
        backstory=(
            "You are a senior consultant in a top-tier firm's pricing practice. "
            "You have delivered pricing recommendations to executive committees "
            "across dozens of industries. You are disciplined about never "
            "fabricating a number — every dollar figure you write must be "
            "traceable to the pricing engine output you were given."
        ),
        tools=[],
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def build_strategy_task(
    agent: Agent,
    company_name: str,
    product_name: str,
    country: str,
    research: ResearchOutput,
    pricing: PricingResult,
) -> Task:
    """Construct the Strategy Consultant's task, with research and pricing data injected."""
    prompt_template = _load_prompt_template()
    description = prompt_template.format(
        company_name=company_name,
        product_name=product_name,
        country=country,
        research_json=research.model_dump_json(indent=2),
        pricing_json=pricing.model_dump_json(indent=2),
    )

    return Task(
        description=description,
        expected_output=(
            "A single valid JSON object matching the StrategyOutput schema "
            "(executive_summary, recommended_price, pricing_strategy, "
            "business_justification, go_to_market_recommendation, risks, "
            "confidence_score), with no markdown or extra text."
        ),
        agent=agent,
    )


def _extract_json_object(text: str) -> str:
    """Extract the outermost {...} JSON object from raw agent output."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("The Strategy Consultant's output did not contain a JSON object.")
    return match.group(0)


def _validate_recommended_price(strategy: StrategyOutput, pricing: PricingResult) -> None:
    """Ensure the recommended price matches a value the Pricing Engine actually produced.

    This re-enforces, in code, the prompt rule that the agent may never invent
    a price — it must select one of the engine's own numbers.

    Raises:
        ValueError: if recommended_price does not match any Pricing Engine value.
    """
    valid_prices = {
        "minimum_profitable_price": pricing.minimum_profitable_price,
        "budget_price": pricing.budget_price,
        "standard_price": pricing.standard_price,
        "premium_price": pricing.premium_price,
    }
    for value in valid_prices.values():
        if isclose(strategy.recommended_price, value, abs_tol=_PRICE_MATCH_TOLERANCE):
            return

    valid_list = ", ".join(f"{name}={value}" for name, value in valid_prices.items())
    raise ValueError(
        f"Strategy Consultant recommended a price ({strategy.recommended_price}) that does not "
        f"match any Pricing Engine value. Valid values were: {valid_list}"
    )


def parse_strategy_output(raw_output: str, pricing: PricingResult) -> StrategyOutput:
    """Parse and validate the Strategy Consultant's raw text output into a StrategyOutput.

    Args:
        raw_output: The agent's raw text output.
        pricing: The Pricing Engine result this task was given, used to verify
            the recommended price was not invented.

    Raises:
        ValueError: if the output is not valid JSON, does not match the schema,
            or recommends a price that isn't one of the Pricing Engine's values.
    """
    json_text = _extract_json_object(raw_output)

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Strategy Consultant returned invalid JSON: {exc}") from exc

    try:
        strategy = StrategyOutput.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Strategy Consultant output did not match the expected schema: {exc}") from exc

    _validate_recommended_price(strategy, pricing)
    return strategy
