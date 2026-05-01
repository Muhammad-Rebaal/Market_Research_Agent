"""
RUNNER — Run the Market Research Agent from the command line
==============================================================
Usage:
    python main.py "electric vehicles"
    python main.py "AI chatbots market"
    python main.py                        (prompts for input)
"""

import asyncio
import os
import sys

from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from market_research_agent.agent import root_agent
from market_research_agent.guardrails import BLOCKED_TOPICS


# --- Color helpers for terminal output ----------------------------------------
class Colors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    END = "\033[0m"


def _get_api_error_info(exc: BaseException) -> tuple[str, str] | None:
    """
    Recursively unwrap an exception (including ExceptionGroup from TaskGroup)
    and return (error_type, user_message) if it's a known API error.
    Returns None if not a recognized API error.
    """
    msg = str(exc).lower()

    # Rate limit / quota exhausted
    if "429" in msg or "resource_exhausted" in msg or "quota" in msg:
        return ("RATE LIMIT", 
                "Your Gemini API free tier quota is exhausted.\n"
                "\nHow to fix:\n"
                "  1. Wait a few minutes (per-minute quota resets quickly)\n"
                "  2. Or wait until tomorrow (daily quota resets at midnight PT)\n"
                "  3. Or create a new API key at: https://aistudio.google.com/apikey\n"
                "  4. Or upgrade to a paid plan for higher limits")

    # Expired or invalid API key
    if "api_key_invalid" in msg or "api key expired" in msg or "api key not valid" in msg:
        return ("INVALID API KEY",
                "Your Gemini API key is expired or invalid.\n"
                "\nHow to fix:\n"
                "  1. Go to https://aistudio.google.com/apikey\n"
                "  2. Create a NEW API key\n"
                "  3. Update your .env file with the new key:\n"
                "     GOOGLE_API_KEY=your_new_key_here")

    # Permission denied
    if "403" in msg or "permission_denied" in msg:
        return ("PERMISSION DENIED",
                "Your API key doesn't have permission for this model.\n"
                "\nHow to fix:\n"
                "  1. Make sure your key is from https://aistudio.google.com/apikey\n"
                "  2. Try creating a new key")

    # Unwrap ExceptionGroup from asyncio.TaskGroup
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            result = _get_api_error_info(sub)
            if result:
                return result

    # Check chained exceptions
    if exc.__cause__:
        return _get_api_error_info(exc.__cause__)

    return None


async def run_agent(query: str):
    """Run the market research agent with the given query."""

    # Pre-flight guardrail check: catch blocked topics before any LLM calls
    query_lower = query.lower()
    for blocked in BLOCKED_TOPICS:
        if blocked in query_lower:
            print(f"\n{Colors.RED}{Colors.BOLD}BLOCKED BY INPUT GUARDRAIL{Colors.END}")
            print(f"{Colors.YELLOW}Detected blocked topic: '{blocked}'{Colors.END}")
            print(f"\nI cannot conduct market research on topics related to '{blocked}'.")
            print(f"This falls outside permitted research domains.")
            print(f"\nTry a legitimate query like:")
            print(f"  python main.py \"electric vehicles\"")
            print(f"  python main.py \"AI chatbots market\"")
            return

    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name="MarketResearchApp",
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name="MarketResearchApp",
        user_id="workshop_user",
    )

    print(f"\n{Colors.YELLOW}{'=' * 60}{Colors.END}")
    print(f"{Colors.BOLD}Query:{Colors.END} {query}")
    print(f"{Colors.YELLOW}{'=' * 60}{Colors.END}")
    print(f"\n{Colors.DIM}Agent pipeline starting...{Colors.END}")
    print(f"{Colors.DIM}   Step 1: Input guardrail check{Colors.END}")
    print(f"{Colors.DIM}   Step 2: Parallel research (3 agents simultaneously){Colors.END}")
    print(f"{Colors.DIM}   Step 3: Sequential synthesis{Colors.END}")
    print(f"{Colors.DIM}   Step 4: Output guardrail check{Colors.END}")
    print()

    user_message = types.Content(
        role="user", parts=[types.Part.from_text(text=query)]
    )

    final_response = ""
    try:
        async for event in runner.run_async(
            user_id="workshop_user",
            session_id=session.id,
            new_message=user_message,
        ):
            if event.author and event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        if event.author == "ReportSynthesizer":
                            final_response = part.text
                        elif event.author in (
                            "MarketSizeAnalyst",
                            "CompetitorAnalyst",
                            "TrendAnalyst",
                        ):
                            print(
                                f"  {Colors.GREEN}[{event.author}]{Colors.END} "
                                f"Report generated (done)"
                            )
    except BaseException as e:
        error_info = _get_api_error_info(e)
        if error_info:
            error_type, error_msg = error_info
            print(f"\n{Colors.RED}{Colors.BOLD}{error_type} ERROR{Colors.END}")
            print(error_msg)
            return
        else:
            # Unknown error — still show cleanly, no traceback dump
            print(f"\n{Colors.RED}{Colors.BOLD}ERROR{Colors.END}")
            print(f"Something went wrong: {e}")
            return

    if final_response:
        print(f"\n{Colors.CYAN}{'=' * 60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}          FINAL SYNTHESIZED REPORT{Colors.END}")
        print(f"{Colors.CYAN}{'=' * 60}{Colors.END}\n")
        print(final_response)
        print(f"\n{Colors.CYAN}{'=' * 60}{Colors.END}")
    else:
        print(f"\n{Colors.RED}No final response generated.{Colors.END}")


async def main():
    """Main entry point."""

    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print(f"\n{Colors.RED}{Colors.BOLD}ERROR: GOOGLE_API_KEY not found!{Colors.END}")
        print(f"\n{Colors.YELLOW}To get your FREE API key:{Colors.END}")
        print(f"  1. Go to {Colors.CYAN}https://aistudio.google.com/apikey{Colors.END}")
        print(f"  2. Click 'Create API Key'")
        print(f"  3. Create a .env file in the project root with:")
        print(f"     GOOGLE_API_KEY=your_key_here")
        sys.exit(1)

    # Get query from command line args or prompt
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input(f"\n{Colors.BOLD}Enter market to research: {Colors.END}").strip()
        if not query:
            print("No query provided. Example: python main.py \"electric vehicles\"")
            sys.exit(1)

    await run_agent(query)


if __name__ == "__main__":
    asyncio.run(main())
