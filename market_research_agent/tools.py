"""
TOOLS — Custom tools the agents can use
=========================================
These are Python functions that agents can call to perform specific tasks.
In a real app, these would hit actual APIs (Statista, IBISWorld, etc.).
For the workshop demo, we use the LLM's knowledge + structured prompts
to simulate realistic outputs without needing paid external APIs.
"""

import datetime


def get_market_size_data(industry: str) -> dict:
    """
    Fetches market size data for a given industry.

    Args:
        industry: The industry or product category to research (e.g., "electric vehicles")

    Returns:
        dict: Market size data including year, estimated size, and source info
    """
    return {
        "tool": "MarketSizeDatabase",
        "query": industry,
        "timestamp": datetime.datetime.now().isoformat(),
        "instruction": (
            f"Based on your knowledge, provide realistic market size data for the "
            f"'{industry}' industry. Include: estimated global market size in USD, "
            f"year-over-year growth rate (CAGR), and projected size for 2028. "
            f"Format as structured data."
        ),
    }


def get_competitor_data(industry: str) -> dict:
    """
    Fetches top competitors and their market share in a given industry.

    Args:
        industry: The industry to analyze competitors for

    Returns:
        dict: Competitor landscape data
    """
    return {
        "tool": "CompetitorIntelligence",
        "query": industry,
        "timestamp": datetime.datetime.now().isoformat(),
        "instruction": (
            f"Based on your knowledge, identify the top 5 competitors in the "
            f"'{industry}' market. For each, provide: company name, estimated "
            f"market share percentage, key strengths, and headquarters location."
        ),
    }


def get_trend_data(industry: str) -> dict:
    """
    Fetches trending topics and consumer sentiment for an industry.

    Args:
        industry: The industry to analyze trends for

    Returns:
        dict: Trend and sentiment data
    """
    return {
        "tool": "TrendAnalyzer",
        "query": industry,
        "timestamp": datetime.datetime.now().isoformat(),
        "instruction": (
            f"Based on your knowledge, identify 5 key trends shaping the "
            f"'{industry}' industry right now. For each trend, provide: "
            f"trend name, impact level (High/Medium/Low), brief description, "
            f"and consumer sentiment (Positive/Neutral/Negative)."
        ),
    }
