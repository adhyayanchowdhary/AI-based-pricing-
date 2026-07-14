"""
models/schemas.py

Pydantic data contracts shared across the entire PricePilot pipeline:

    CompanyInput  -> Research Agent -> ResearchOutput
    ResearchOutput + PricingResult -> Strategy Consultant -> StrategyOutput

Keeping every boundary as a typed Pydantic model means each stage
(research, pricing math, strategy) can be developed, tested, and
serialized independently, and the Streamlit dashboard can render any
stage's output without guessing at dict keys.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# User input (sidebar form)
# ---------------------------------------------------------------------------


class CompanyInput(BaseModel):
    """Raw inputs collected from the sidebar form before analysis runs."""

    company_name: str = Field(..., min_length=1, description="Name of the company being analyzed.")
    product_name: str = Field(..., min_length=1, description="Name of the product/service to price.")
    country: str = Field(..., min_length=1, description="Primary market/country for the analysis.")
    cost_per_unit: float = Field(..., gt=0, description="Fully-loaded cost to produce/deliver one unit.")
    desired_margin_percent: float = Field(
        ..., gt=0, lt=100, description="Target gross margin, expressed as a percentage (e.g., 40)."
    )
    pdf_text: Optional[str] = Field(
        default=None, description="Extracted text from an optional uploaded PDF (e.g., a company brief)."
    )


# ---------------------------------------------------------------------------
# Research Agent output
# ---------------------------------------------------------------------------


class CompetitorPrice(BaseModel):
    """A single competitor's observed or estimated price point."""

    competitor_name: str = Field(..., min_length=1, description="Name of the competitor or product.")
    price: float = Field(..., gt=0, description="Competitor's price for a comparable unit/offering.")
    notes: Optional[str] = Field(default=None, description="Context on how this price was derived or positioned.")


class ResearchOutput(BaseModel):
    """Structured market research produced by the Research Agent.

    The Research Agent never recommends a price — it strictly gathers and
    organizes market context that downstream stages consume.
    """

    company_summary: str = Field(..., min_length=1, description="Concise summary of the company and its offering.")
    competitors: list[str] = Field(default_factory=list, description="Names of key competitors identified.")
    competitor_prices: list[CompetitorPrice] = Field(
        default_factory=list, description="Known or estimated competitor price points."
    )
    market_trends: list[str] = Field(default_factory=list, description="Relevant trends affecting demand or pricing.")
    customer_segments: list[str] = Field(default_factory=list, description="Key customer segments for this product.")
    opportunities: list[str] = Field(default_factory=list, description="Market opportunities worth pursuing.")
    risks: list[str] = Field(default_factory=list, description="Market-side risks (competitive, regulatory, demand).")


# ---------------------------------------------------------------------------
# Pricing Engine output (pure Python, no AI)
# ---------------------------------------------------------------------------


class PricingScenario(BaseModel):
    """One of the three pricing scenarios (Budget / Standard / Premium)."""

    name: str = Field(..., min_length=1, description="Scenario label, e.g., 'Budget', 'Standard', 'Premium'.")
    price: float = Field(..., gt=0, description="Price point for this scenario.")
    gross_margin_percent: float = Field(..., description="Resulting gross margin percentage at this price.")
    margin_per_unit: float = Field(..., description="Absolute profit per unit at this price.")
    rationale: str = Field(..., min_length=1, description="One-line explanation of how this scenario is positioned.")


class PricingResult(BaseModel):
    """Deterministic output of the Pricing Engine. No AI-generated numbers."""

    cost_per_unit: float = Field(..., gt=0)
    desired_margin_percent: float = Field(..., gt=0, lt=100)
    minimum_profitable_price: float = Field(
        ..., gt=0, description="Lowest price that satisfies the desired margin on cost."
    )
    average_competitor_price: Optional[float] = Field(
        default=None, description="Mean of researched competitor prices, if any were found."
    )
    budget_price: float = Field(..., gt=0, description="Lower-end scenario price.")
    standard_price: float = Field(..., gt=0, description="Mid-point scenario price.")
    premium_price: float = Field(..., gt=0, description="Upper-end scenario price.")
    gross_margin_percent: float = Field(..., description="Gross margin percentage achieved at the standard price.")
    scenarios: list[PricingScenario] = Field(
        default_factory=list, description="The three pricing scenarios (Budget, Standard, Premium)."
    )


# ---------------------------------------------------------------------------
# Strategy Consultant output
# ---------------------------------------------------------------------------


class StrategyOutput(BaseModel):
    """Final executive-facing recommendation produced by the Strategy Consultant.

    The Strategy Consultant must only reference prices that already exist in
    the PricingResult it was given — it never invents new numbers.
    """

    executive_summary: str = Field(..., min_length=1, description="2-4 sentence executive summary.")
    recommended_price: float = Field(..., gt=0, description="Final recommended price, must match a Pricing Engine value.")
    pricing_strategy: str = Field(..., min_length=1, description="Named strategy, e.g., 'Value-based premium'.")
    business_justification: str = Field(..., min_length=1, description="Why this price/strategy makes sense.")
    go_to_market_recommendation: str = Field(..., min_length=1, description="How to launch/communicate this price.")
    risks: list[str] = Field(default_factory=list, description="Key risks to the recommended strategy.")
    confidence_score: int = Field(..., ge=0, le=100, description="Consultant's confidence in this recommendation (0-100).")

    @field_validator("confidence_score")
    @classmethod
    def _round_confidence(cls, value: int) -> int:
        return max(0, min(100, int(value)))


# ---------------------------------------------------------------------------
# Combined report used by the dashboard
# ---------------------------------------------------------------------------


class PricingAnalysisReport(BaseModel):
    """Full pipeline output: everything the dashboard needs to render."""

    company_input: CompanyInput
    research: ResearchOutput
    pricing: PricingResult
    strategy: StrategyOutput
