"""
services/pricing_engine.py

Pure-Python pricing calculations. No AI, no external calls — every number
here is deterministic and traceable back to cost, desired margin, and
researched competitor prices. The Strategy Consultant agent is only ever
allowed to reference numbers produced by this module.

Margin convention: "gross margin" is expressed as margin-on-price
(i.e., (price - cost) / price), which is the standard convention in
pricing strategy work (as opposed to markup-on-cost).
"""

from __future__ import annotations

from statistics import mean

from models.schemas import CompetitorPrice, PricingResult, PricingScenario

# Fallback scenario spread (percentage points) used only when no competitor
# pricing data was found by the Research Agent, so scenarios are still
# distinct and grounded in the desired margin rather than in market data.
_FALLBACK_BUDGET_MARGIN_DELTA = 7.0
_FALLBACK_PREMIUM_MARGIN_DELTA = 12.0
_MIN_MARGIN_FLOOR_PERCENT = 1.0
_MAX_MARGIN_CEILING_PERCENT = 95.0

# Market-anchored scenario spread (multipliers) used when competitor
# pricing data is available.
_BUDGET_DISCOUNT_MULTIPLIER = 0.90
_PREMIUM_PREMIUM_MULTIPLIER = 1.20


def calculate_minimum_profitable_price(cost_per_unit: float, desired_margin_percent: float) -> float:
    """Return the price required to hit the desired gross margin on cost.

    price = cost / (1 - margin%)

    Raises:
        ValueError: if cost is not positive or margin is not in (0, 100).
    """
    if cost_per_unit <= 0:
        raise ValueError("cost_per_unit must be positive.")
    if not (0 < desired_margin_percent < 100):
        raise ValueError("desired_margin_percent must be between 0 and 100 (exclusive).")

    return cost_per_unit / (1 - desired_margin_percent / 100)


def calculate_average_competitor_price(competitor_prices: list[CompetitorPrice]) -> float | None:
    """Return the mean of researched competitor prices, or None if there are none."""
    valid_prices = [cp.price for cp in competitor_prices if cp.price > 0]
    if not valid_prices:
        return None
    return mean(valid_prices)


def calculate_gross_margin_percent(price: float, cost_per_unit: float) -> float:
    """Return gross margin percentage (margin-on-price) for a given price and cost.

    Raises:
        ValueError: if price is not positive.
    """
    if price <= 0:
        raise ValueError("price must be positive.")
    return (price - cost_per_unit) / price * 100


def _build_market_anchored_scenarios(
    minimum_profitable_price: float,
    average_competitor_price: float,
    cost_per_unit: float,
) -> tuple[float, float, float]:
    """Compute (budget, standard, premium) prices anchored to competitor pricing.

    The standard price is set at parity with the market unless the
    company's own cost structure requires a higher price to stay
    profitable, in which case the profitability floor wins. Budget and
    premium are then offset from standard, always respecting the same
    profitability floor.
    """
    standard_price = max(minimum_profitable_price, average_competitor_price)
    budget_price = max(minimum_profitable_price, standard_price * _BUDGET_DISCOUNT_MULTIPLIER)
    premium_price = max(minimum_profitable_price, standard_price * _PREMIUM_PREMIUM_MULTIPLIER)
    return budget_price, standard_price, premium_price


def _build_cost_anchored_scenarios(
    cost_per_unit: float,
    desired_margin_percent: float,
) -> tuple[float, float, float]:
    """Compute (budget, standard, premium) prices purely from margin tiers.

    Used when no competitor pricing data is available, so the three
    scenarios remain distinct and are grounded in margin tiers around the
    user's desired margin rather than in market benchmarks.
    """
    budget_margin = max(desired_margin_percent - _FALLBACK_BUDGET_MARGIN_DELTA, _MIN_MARGIN_FLOOR_PERCENT)
    premium_margin = min(desired_margin_percent + _FALLBACK_PREMIUM_MARGIN_DELTA, _MAX_MARGIN_CEILING_PERCENT)

    budget_price = calculate_minimum_profitable_price(cost_per_unit, budget_margin)
    standard_price = calculate_minimum_profitable_price(cost_per_unit, desired_margin_percent)
    premium_price = calculate_minimum_profitable_price(cost_per_unit, premium_margin)
    return budget_price, standard_price, premium_price


def _scenario(name: str, price: float, cost_per_unit: float, rationale: str) -> PricingScenario:
    """Build a fully-populated PricingScenario for a given price point."""
    return PricingScenario(
        name=name,
        price=round(price, 2),
        gross_margin_percent=round(calculate_gross_margin_percent(price, cost_per_unit), 2),
        margin_per_unit=round(price - cost_per_unit, 2),
        rationale=rationale,
    )


def run_pricing_engine(
    cost_per_unit: float,
    desired_margin_percent: float,
    competitor_prices: list[CompetitorPrice],
) -> PricingResult:
    """Run the full deterministic pricing calculation.

    Args:
        cost_per_unit: Fully-loaded cost to produce/deliver one unit.
        desired_margin_percent: Target gross margin percentage (0-100 exclusive).
        competitor_prices: Competitor price points from the Research Agent (may be empty).

    Returns:
        A PricingResult with the minimum profitable price, average competitor
        price (if any), three pricing scenarios, and the resulting gross margin.

    Raises:
        ValueError: if cost_per_unit or desired_margin_percent are out of range.
    """
    minimum_profitable_price = calculate_minimum_profitable_price(cost_per_unit, desired_margin_percent)
    average_competitor_price = calculate_average_competitor_price(competitor_prices)

    if average_competitor_price is not None:
        budget_price, standard_price, premium_price = _build_market_anchored_scenarios(
            minimum_profitable_price, average_competitor_price, cost_per_unit
        )
        budget_rationale = "Priced below market average to compete on value, without dipping below the profitability floor."
        standard_rationale = "Priced at market parity while guaranteeing the target margin is met."
        premium_rationale = "Priced above market average to capture willingness-to-pay from value-seeking segments."
    else:
        budget_price, standard_price, premium_price = _build_cost_anchored_scenarios(
            cost_per_unit, desired_margin_percent
        )
        budget_rationale = "No competitor data found; priced at a reduced margin to support a price-led entry."
        standard_rationale = "No competitor data found; priced at exactly the desired margin."
        premium_rationale = "No competitor data found; priced at an elevated margin for a value-based position."

    scenarios = [
        _scenario("Budget", budget_price, cost_per_unit, budget_rationale),
        _scenario("Standard", standard_price, cost_per_unit, standard_rationale),
        _scenario("Premium", premium_price, cost_per_unit, premium_rationale),
    ]

    return PricingResult(
        cost_per_unit=round(cost_per_unit, 2),
        desired_margin_percent=round(desired_margin_percent, 2),
        minimum_profitable_price=round(minimum_profitable_price, 2),
        average_competitor_price=round(average_competitor_price, 2) if average_competitor_price is not None else None,
        budget_price=round(budget_price, 2),
        standard_price=round(standard_price, 2),
        premium_price=round(premium_price, 2),
        gross_margin_percent=round(calculate_gross_margin_percent(standard_price, cost_per_unit), 2),
        scenarios=scenarios,
    )
