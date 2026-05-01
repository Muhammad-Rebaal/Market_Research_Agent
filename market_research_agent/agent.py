"""
AGENT — The Multi-Agent Market Research System
=================================================
Demonstrates ALL key ADK concepts in one cohesive agent:

  1. LlmAgent        - Individual specialist agents (powered by Gemini)
  2. ParallelAgent   - Run 3 research agents SIMULTANEOUSLY (fan-out)
  3. SequentialAgent  - Pipeline: Gather then Synthesize (fan-in)
  4. Guardrails      - Input + Output safety callbacks
  5. Tools           - Custom Python functions agents can call
  6. Session State   - Shared state between agents via output_key
"""

from google.adk.agents import LlmAgent, SequentialAgent, ParallelAgent

from .guardrails import input_guardrail, output_guardrail
from .tools import get_market_size_data, get_competitor_data, get_trend_data


# ==============================================================================
# STEP 1: Define three SPECIALIST agents (these run in PARALLEL)
# ==============================================================================

# Agent 1: Market Size Analyst
market_size_agent = LlmAgent(
    name="MarketSizeAnalyst",
    model="gemini-2.0-flash",
    instruction="""You are a Market Size Analyst. Your job is to analyze the market 
    size and growth potential for the given industry/product.
    
    Use the get_market_size_data tool to fetch data, then provide a structured analysis with:
    - Current global market size (in USD)
    - Year-over-year growth rate (CAGR)
    - Projected market size for 2028
    - Key growth drivers
    
    Be specific with numbers. Format your response with clear headers and bullet points.
    Start your response with "## Market Size Analysis"
    """,
    tools=[get_market_size_data],
    output_key="market_size_report",  # Saves output to session state
)

# Agent 2: Competitor Intelligence Analyst
competitor_agent = LlmAgent(
    name="CompetitorAnalyst",
    model="gemini-2.0-flash",
    instruction="""You are a Competitive Intelligence Analyst. Your job is to map the 
    competitive landscape for the given industry/product.
    
    Use the get_competitor_data tool to fetch data, then provide a structured analysis with:
    - Top 5 competitors with market share estimates
    - Each competitor's key strengths and weaknesses
    - Competitive moat analysis
    - Potential disruptors to watch
    
    Be specific and data-driven. Format with clear headers and a comparison table.
    Start your response with "## Competitive Landscape"
    """,
    tools=[get_competitor_data],
    output_key="competitor_report",
)

# Agent 3: Trend & Sentiment Analyst
trend_agent = LlmAgent(
    name="TrendAnalyst",
    model="gemini-2.0-flash",
    instruction="""You are a Market Trends & Consumer Sentiment Analyst. Your job is to 
    identify trends and gauge consumer sentiment for the given industry/product.
    
    Use the get_trend_data tool to fetch data, then provide a structured analysis with:
    - Top 5 industry trends with impact assessment
    - Consumer sentiment overview (positive/negative/neutral)
    - Emerging opportunities
    - Potential risks and challenges
    
    Be insightful and forward-looking. Format with clear headers and bullet points.
    Start your response with "## Trends & Sentiment Analysis"
    """,
    tools=[get_trend_data],
    output_key="trend_report",
)


# ==============================================================================
# STEP 2: Combine specialists into a PARALLEL agent (fan-out)
# ==============================================================================
# All three analysts work SIMULTANEOUSLY on the same query — saves time!

parallel_research_team = ParallelAgent(
    name="ParallelResearchTeam",
    sub_agents=[market_size_agent, competitor_agent, trend_agent],
    description="Runs all three research analysts in parallel to gather data simultaneously",
)


# ==============================================================================
# STEP 3: Define the SYNTHESIZER agent (runs after parallel research)
# ==============================================================================
# This agent reads all three reports from session state and creates a final report.

synthesizer_agent = LlmAgent(
    name="ReportSynthesizer",
    model="gemini-2.0-flash",
    instruction="""You are a Senior Market Research Director. Your job is to synthesize 
    multiple research reports into a single, comprehensive executive briefing.
    
    You have access to three research reports from your team stored in the session state:
    - Market Size Report: {market_size_report}
    - Competitor Report: {competitor_report}
    - Trend Report: {trend_report}
    
    Create a polished EXECUTIVE BRIEFING that:
    1. Opens with a one-paragraph Executive Summary
    2. Highlights the 3 most critical findings across all reports
    3. Provides a clear Market Opportunity Score (1-10) with justification
    4. Lists Top 3 Strategic Recommendations
    5. Identifies the single biggest risk
    
    Format it professionally with headers, bullet points, and bold key metrics.
    Start with "# Executive Market Research Briefing"
    End with a "---" line and a note: "Generated by AI Market Research Agent | Powered by Google ADK"
    """,
    # GUARDRAILS attached to the synthesizer (the user-facing agent)
    before_model_callback=input_guardrail,
    after_model_callback=output_guardrail,
    output_key="final_report",
)


# ==============================================================================
# STEP 4: Orchestrate everything with a SEQUENTIAL agent
# ==============================================================================
# Pipeline: [User Query] -> [Parallel Research] -> [Synthesis] -> [Final Report]

root_agent = SequentialAgent(
    name="MarketResearchOrchestrator",
    sub_agents=[parallel_research_team, synthesizer_agent],
    description=(
        "A multi-agent market research system that runs parallel analysis "
        "(market size, competitors, trends) then synthesizes findings into "
        "an executive briefing — with safety guardrails."
    ),
)
