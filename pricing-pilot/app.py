"""
app.py

PricePilot — AI Pricing Strategy Advisor.

A consulting-style Streamlit dashboard: the user fills in company inputs
in the sidebar, clicks "Run Pricing Analysis", and the app runs the full
pipeline (Research Agent -> Pricing Engine -> Strategy Consultant) and
renders an executive pricing report. There is no chat interface — this is
a single-shot analysis tool.
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

from agents.crew import PricingAnalysisError, run_pricing_analysis
from config import (
    APP_ICON,
    APP_TAGLINE,
    APP_TITLE,
    MAX_COST_PER_UNIT,
    MAX_MARGIN_PERCENT,
    MIN_COST_PER_UNIT,
    MIN_MARGIN_PERCENT,
    get_settings,
)
from models.schemas import CompanyInput, PricingAnalysisReport
from tools.pdf_reader import extract_pdf_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Setup / guard rails
# ---------------------------------------------------------------------------


def _ensure_settings_or_stop() -> None:
    """Verify required configuration is present, otherwise show setup guidance and halt."""
    try:
        get_settings()
    except ValidationError:
        st.title(f"{APP_ICON} {APP_TITLE}")
        st.error(
            "**OPENAI_API_KEY is not configured.** Copy `.env.example` to `.env`, "
            "add your OpenAI API key, and restart the app."
        )
        st.stop()


# ---------------------------------------------------------------------------
# Sidebar: company form + PDF upload + run button
# ---------------------------------------------------------------------------


def _render_sidebar_form() -> tuple[CompanyInput | None, bool]:
    """Render the sidebar company form.

    Returns:
        A tuple of (company_input, submitted). company_input is None if the
        form was not submitted, or if it was submitted with invalid inputs
        (in which case an error has already been shown in the sidebar).
    """
    st.sidebar.header("Company Inputs")

    with st.sidebar.form("company_form"):
        company_name = st.text_input("Company Name", placeholder="e.g., Acme Robotics")
        product_name = st.text_input("Product Name", placeholder="e.g., Acme X1 Vacuum Robot")
        country = st.text_input("Country / Primary Market", placeholder="e.g., United States")
        cost_per_unit = st.number_input(
            "Cost Per Unit",
            min_value=MIN_COST_PER_UNIT,
            max_value=MAX_COST_PER_UNIT,
            value=50.0,
            step=1.0,
            help="Fully-loaded cost to produce/deliver one unit.",
        )
        desired_margin_percent = st.slider(
            "Desired Profit Margin (%)",
            min_value=MIN_MARGIN_PERCENT,
            max_value=MAX_MARGIN_PERCENT,
            value=40.0,
            step=1.0,
            help="Target gross margin, expressed as a percentage of price.",
        )
        uploaded_pdf = st.file_uploader(
            "Upload Supporting PDF (optional)",
            type=["pdf"],
            help="e.g., a company brief, product spec, or annual report excerpt.",
        )
        submitted = st.form_submit_button("Run Pricing Analysis", use_container_width=True)

    if not submitted:
        return None, False

    pdf_text: str | None = None
    if uploaded_pdf is not None:
        try:
            settings = get_settings()
            pdf_text = extract_pdf_text(uploaded_pdf, max_characters=settings.max_pdf_characters)
        except ValueError as exc:
            st.sidebar.error(f"Could not read the uploaded PDF: {exc}")
            return None, True

    try:
        company_input = CompanyInput(
            company_name=company_name,
            product_name=product_name,
            country=country,
            cost_per_unit=cost_per_unit,
            desired_margin_percent=desired_margin_percent,
            pdf_text=pdf_text,
        )
    except ValidationError as exc:
        st.sidebar.error(f"Please check your inputs: {exc.errors()[0]['msg']}")
        return None, True

    return company_input, True


# ---------------------------------------------------------------------------
# Main page: report sections
# ---------------------------------------------------------------------------


def _render_executive_summary(report: PricingAnalysisReport) -> None:
    st.subheader(f"{report.company_input.company_name} — {report.company_input.product_name}")
    st.caption(f"Primary market: {report.company_input.country}")
    st.markdown("#### Executive Summary")
    st.write(report.strategy.executive_summary)


def _render_key_metrics(report: PricingAnalysisReport) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Recommended Price", f"${report.strategy.recommended_price:,.2f}")
    col2.metric("Pricing Strategy", report.strategy.pricing_strategy)
    col3.metric("Gross Margin (Standard)", f"{report.pricing.gross_margin_percent:.1f}%")
    col4.metric("Confidence Score", f"{report.strategy.confidence_score}/100")
    st.progress(report.strategy.confidence_score / 100)


def _render_competitor_table(report: PricingAnalysisReport) -> None:
    st.markdown("#### Competitor Pricing")
    competitor_prices = report.research.competitor_prices
    if not competitor_prices:
        st.info("No competitor pricing data was found during research.")
        return
    table = pd.DataFrame(
        [
            {"Competitor": cp.competitor_name, "Price": cp.price, "Notes": cp.notes or ""}
            for cp in competitor_prices
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def _render_competitor_chart(report: PricingAnalysisReport) -> None:
    competitor_prices = report.research.competitor_prices
    if not competitor_prices:
        return
    names = [cp.competitor_name for cp in competitor_prices]
    prices = [cp.price for cp in competitor_prices]

    fig = go.Figure(data=[go.Bar(x=names, y=prices, marker_color="#6C63FF", name="Competitor Price")])
    fig.add_hline(
        y=report.strategy.recommended_price,
        line_dash="dash",
        line_color="#FF4B4B",
        annotation_text=f"Recommended: ${report.strategy.recommended_price:,.2f}",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Competitor Pricing vs. Recommended Price",
        xaxis_title="Competitor",
        yaxis_title="Price",
        showlegend=False,
        height=380,
        margin={"t": 50, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_market_trends(report: PricingAnalysisReport) -> None:
    st.markdown("#### Market Trends")
    trends = report.research.market_trends
    if not trends:
        st.info("No market trends were identified during research.")
        return
    for trend in trends:
        st.markdown(f"- {trend}")


def _render_pricing_scenarios_table(report: PricingAnalysisReport) -> None:
    st.markdown("#### Pricing Scenarios")
    table = pd.DataFrame(
        [
            {
                "Scenario": s.name,
                "Price": s.price,
                "Gross Margin %": s.gross_margin_percent,
                "Margin / Unit": s.margin_per_unit,
                "Rationale": s.rationale,
            }
            for s in report.pricing.scenarios
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


def _render_pricing_scenario_chart(report: PricingAnalysisReport) -> None:
    scenarios = report.pricing.scenarios
    names = [s.name for s in scenarios]
    prices = [s.price for s in scenarios]
    scenario_colors = {"Budget": "#8FD694", "Standard": "#6C63FF", "Premium": "#FFB84C"}
    colors = [scenario_colors.get(s.name, "#6C63FF") for s in scenarios]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=prices,
                marker_color=colors,
                text=[f"${p:,.2f}" for p in prices],
                textposition="outside",
            )
        ]
    )
    fig.add_hline(
        y=report.pricing.minimum_profitable_price,
        line_dash="dot",
        line_color="#FF4B4B",
        annotation_text=f"Min. Profitable Price: ${report.pricing.minimum_profitable_price:,.2f}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Pricing Scenarios",
        yaxis_title="Price",
        showlegend=False,
        height=380,
        margin={"t": 50, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_strategy_recommendation(report: PricingAnalysisReport) -> None:
    st.markdown("#### Strategy Recommendation")
    st.markdown(f"**Pricing Strategy:** {report.strategy.pricing_strategy}")
    st.markdown("**Business Justification**")
    st.write(report.strategy.business_justification)
    st.markdown("**Go-To-Market Recommendation**")
    st.write(report.strategy.go_to_market_recommendation)


def _render_risks(report: PricingAnalysisReport) -> None:
    st.markdown("#### Risks")
    risks = report.strategy.risks
    if not risks:
        st.info("No specific risks were flagged.")
        return
    for risk in risks:
        st.markdown(f"- {risk}")


def _render_report(report: PricingAnalysisReport) -> None:
    """Render the full executive report for a completed pricing analysis."""
    _render_executive_summary(report)
    st.divider()
    _render_key_metrics(report)
    st.divider()

    left, right = st.columns(2)
    with left:
        _render_competitor_table(report)
        _render_competitor_chart(report)
    with right:
        _render_pricing_scenarios_table(report)
        _render_pricing_scenario_chart(report)

    st.divider()
    _render_market_trends(report)
    st.divider()
    _render_strategy_recommendation(report)
    st.divider()
    _render_risks(report)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    _ensure_settings_or_stop()

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption(APP_TAGLINE)

    company_input, submitted = _render_sidebar_form()

    if submitted and company_input is not None:
        with st.spinner(
            "Running pricing analysis — researching the market, calculating pricing "
            "scenarios, and drafting the executive recommendation..."
        ):
            try:
                st.session_state["report"] = run_pricing_analysis(company_input)
            except PricingAnalysisError as exc:
                logger.exception("Pricing analysis failed during stage: %s", exc.stage)
                st.error(f"Pricing analysis failed during the **{exc.stage}** stage: {exc.original_error}")

    report = st.session_state.get("report")
    if report is None:
        st.info(
            "Fill in the company inputs in the sidebar and click **Run Pricing Analysis** "
            "to generate an executive pricing report."
        )
        return

    _render_report(report)


if __name__ == "__main__":
    main()
