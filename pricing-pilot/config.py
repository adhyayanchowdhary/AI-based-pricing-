"""
config.py

Centralized configuration for PricePilot.

Loads environment variables via python-dotenv and exposes a single,
validated Settings object (Pydantic) used by the agents, tools, and
services. Also defines small app-wide constants (title, bounds, paths)
that are not environment-driven.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

# Load variables from a local .env file into the process environment.
# This is a no-op if no .env file is present (e.g., in some deployments
# where env vars are injected directly).
load_dotenv()


class Settings(BaseModel):
    """Typed, validated application settings sourced from environment variables."""

    openai_api_key: str = Field(
        ..., description="API key for the OpenAI client used by the CrewAI agents."
    )
    openai_model_name: str = Field(
        default="gpt-5", description="Chat model used by both CrewAI agents."
    )
    serpapi_api_key: str = Field(
        default="", description="Optional SerpAPI key for richer web search results."
    )

    request_timeout_seconds: int = Field(
        default=15, ge=1, description="Timeout (seconds) for outbound HTTP requests."
    )
    max_pdf_characters: int = Field(
        default=8000,
        ge=500,
        description="Max characters of extracted PDF text passed to the Research Agent.",
    )
    max_search_results: int = Field(
        default=5, ge=1, le=20, description="Max web search results fetched per query."
    )

    @field_validator("openai_api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return value.strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build (and cache) the application Settings from environment variables.

    Raises:
        pydantic.ValidationError: if required settings (e.g., OPENAI_API_KEY)
            are missing or invalid. Callers (typically app.py) should catch
            this and render a friendly setup message instead of crashing.
    """
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model_name=os.getenv("OPENAI_MODEL_NAME", "gpt-5"),
        serpapi_api_key=os.getenv("SERPAPI_API_KEY", ""),
    )


# --- App-wide constants (not environment-driven) ---------------------------

APP_TITLE = "PricePilot – AI Pricing Strategy Advisor"
APP_ICON = "💲"
APP_TAGLINE = "AI-accelerated pricing strategy, from raw inputs to an executive report."

# Sanity bounds used to validate user-entered pricing inputs in the UI.
MIN_COST_PER_UNIT = 0.01
MAX_COST_PER_UNIT = 1_000_000.0
MIN_MARGIN_PERCENT = 1.0
MAX_MARGIN_PERCENT = 95.0

# Prompt template file locations, read by the agents at build time.
PROMPTS_DIR = "prompts"
RESEARCH_PROMPT_FILE = f"{PROMPTS_DIR}/research_prompt.txt"
STRATEGY_PROMPT_FILE = f"{PROMPTS_DIR}/strategy_prompt.txt"
