"""
agents/crew.py

Orchestrates the full PricePilot pipeline:

    CompanyInput
        -> Research Agent (CrewAI)      -> ResearchOutput
        -> Pricing Engine (pure Python) -> PricingResult
        -> Strategy Consultant (CrewAI) -> StrategyOutput
        -> PricingAnalysisReport

This is the only module that wires the three stages together. Each stage
lives in its own file (agents/research_agent.py, services/pricing_engine.py,
agents/strategy_agent.py) and is independently testable.
"""

from __future__ import annotations

from crewai import Crew, Process

from agents.research_agent import build_research_agent, build_research_task, parse_research_output
from agents.strategy_agent import build_strategy_agent, build_strategy_task, parse_strategy_output
from models.schemas import CompanyInput, PricingAnalysisReport, PricingResult, ResearchOutput, StrategyOutput
from services.pricing_engine import run_pricing_engine


class PricingAnalysisError(Exception):
    """Raised when a pipeline stage fails, carrying the stage name for a precise UI error."""

    def __init__(self, stage: str, original_error: Exception) -> None:
        self.stage = stage
        self.original_error = original_error
        super().__init__(f"[{stage}] {original_error}")


def _run_research_stage(company_input: CompanyInput) -> ResearchOutput:
    """Run the Research Agent and return a validated ResearchOutput."""
    agent = build_research_agent()
    task = build_research_task(
        agent=agent,
        company_name=company_input.company_name,
        product_name=company_input.product_name,
        country=company_input.country,
        pdf_text=company_input.pdf_text,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)

    try:
        result = crew.kickoff()
        raw_output = getattr(result, "raw", None) or str(result)
        return parse_research_output(raw_output)
    except Exception as exc:  # noqa: BLE001 - normalize any stage failure for the caller
        raise PricingAnalysisError("Research Agent", exc) from exc


def _run_pricing_stage(company_input: CompanyInput, research: ResearchOutput) -> PricingResult:
    """Run the deterministic Pricing Engine and return a PricingResult."""
    try:
        return run_pricing_engine(
            cost_per_unit=company_input.cost_per_unit,
            desired_margin_percent=company_input.desired_margin_percent,
            competitor_prices=research.competitor_prices,
        )
    except Exception as exc:  # noqa: BLE001
        raise PricingAnalysisError("Pricing Engine", exc) from exc


def _run_strategy_stage(company_input: CompanyInput, research: ResearchOutput, pricing: PricingResult) -> StrategyOutput:
    """Run the Strategy Consultant and return a validated StrategyOutput."""
    agent = build_strategy_agent()
    task = build_strategy_task(
        agent=agent,
        company_name=company_input.company_name,
        product_name=company_input.product_name,
        country=company_input.country,
        research=research,
        pricing=pricing,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)

    try:
        result = crew.kickoff()
        raw_output = getattr(result, "raw", None) or str(result)
        return parse_strategy_output(raw_output, pricing)
    except Exception as exc:  # noqa: BLE001
        raise PricingAnalysisError("Strategy Consultant", exc) from exc


def run_pricing_analysis(company_input: CompanyInput) -> PricingAnalysisReport:
    """Run the full PricePilot pipeline end-to-end for one company/product.

    Args:
        company_input: Validated user inputs from the sidebar form.

    Returns:
        A complete PricingAnalysisReport ready for the dashboard to render.

    Raises:
        PricingAnalysisError: if any pipeline stage fails. `.stage` identifies
            which one (Research Agent, Pricing Engine, or Strategy Consultant)
            so the UI can surface a precise, actionable error message.
    """
    research = _run_research_stage(company_input)
    pricing = _run_pricing_stage(company_input, research)
    strategy = _run_strategy_stage(company_input, research, pricing)

    return PricingAnalysisReport(
        company_input=company_input,
        research=research,
        pricing=pricing,
        strategy=strategy,
    )
