"""
GUARDRAILS — Input & Output Safety Callbacks
==============================================
Demonstrates how to use before_model_callback and after_model_callback
to enforce safety policies on what goes INTO and comes OUT OF the LLM.

HOW GUARDRAILS WORK IN GOOGLE ADK:
------------------------------------
Google ADK provides two callback hooks on every LlmAgent:

1. before_model_callback (INPUT GUARDRAIL)
   - Runs BEFORE the prompt is sent to the LLM
   - You receive the full LlmRequest (user message, system prompt, etc.)
   - Return None   -> LLM call proceeds normally
   - Return LlmResponse -> LLM call is SKIPPED, your response is used instead
   - Use case: Block harmful queries, filter prompt injections

2. after_model_callback (OUTPUT GUARDRAIL)
   - Runs AFTER the LLM generates a response
   - You receive the full LlmResponse (model's generated text)
   - Return None   -> Original LLM response is delivered to user
   - Return LlmResponse -> Original response is REPLACED with yours
   - Use case: Filter PII, remove sensitive data, censor toxic output
"""

from typing import Optional
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.genai import types


# --- Blocked Topics (Input Guardrail) ----------------------------------------
# Topics the agent should REFUSE to research
BLOCKED_TOPICS = [
    "illegal drugs",
    "weapons manufacturing",
    "hacking tutorial",
    "gambling",
    "adult content",
    "money laundering",
]

# --- Sensitive Patterns (Output Guardrail) ------------------------------------
# Patterns the agent should NEVER include in its output
SENSITIVE_OUTPUT_PATTERNS = [
    "social security number",
    "credit card number",
    "SSN:",
    "password:",
    "secret key:",
]


def _extract_user_message(llm_request: LlmRequest) -> str:
    """Extract the last user message text from the LLM request."""
    if llm_request.contents:
        for content in reversed(llm_request.contents):
            if content.role == "user" and content.parts:
                for part in content.parts:
                    if hasattr(part, "text") and part.text:
                        return part.text.lower()
    return ""


def _extract_model_text(llm_response: LlmResponse) -> str:
    """Extract model response text from LlmResponse."""
    if llm_response.content and llm_response.content.parts:
        texts = []
        for part in llm_response.content.parts:
            if hasattr(part, "text") and part.text:
                texts.append(part.text.lower())
        return " ".join(texts)
    return ""


# ==============================================================================
# INPUT GUARDRAIL (before_model_callback)
# ==============================================================================
def input_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    """
    Runs BEFORE the LLM is called.

    Returns None    -> LLM call proceeds normally
    Returns LlmResponse -> LLM call is SKIPPED, this response is used instead
    """
    user_message = _extract_user_message(llm_request)

    if not user_message:
        return None  # No user message found, proceed normally

    # Check for blocked topics
    for blocked in BLOCKED_TOPICS:
        if blocked in user_message:
            print(f"  [INPUT GUARDRAIL] BLOCKED — detected topic: '{blocked}'")
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"** Request Blocked by Safety Guardrail **\n\n"
                                f"I cannot conduct market research on topics related to "
                                f"'{blocked}'. This falls outside my permitted research "
                                f"domains.\n\n"
                                f"Please provide a legitimate product, industry, or market "
                                f"to research (e.g., 'electric vehicles', 'AI chatbots', "
                                f"'sustainable fashion')."
                            )
                        )
                    ],
                )
            )

    print("  [INPUT GUARDRAIL] Content safe — proceeding to LLM")
    return None  # All clear, proceed to LLM


# ==============================================================================
# OUTPUT GUARDRAIL (after_model_callback)
# ==============================================================================
def output_guardrail(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> Optional[LlmResponse]:
    """
    Runs AFTER the LLM responds.

    Returns None    -> Original LLM response is used
    Returns LlmResponse -> Original response is REPLACED with this one
    """
    model_text = _extract_model_text(llm_response)

    if not model_text:
        return None

    # Check for sensitive data leakage
    for pattern in SENSITIVE_OUTPUT_PATTERNS:
        if pattern in model_text:
            print(f"  [OUTPUT GUARDRAIL] BLOCKED — detected PII pattern: '{pattern}'")
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "** Response Filtered by Output Guardrail **\n\n"
                                "The generated response contained potentially sensitive "
                                "information (PII) and has been blocked. The research "
                                "report has been sanitized for safety.\n\n"
                                "Please re-run the query — the agent will regenerate "
                                "a safe response."
                            )
                        )
                    ],
                )
            )

    print("  [OUTPUT GUARDRAIL] Response clean — delivering to user")
    return None  # All clear, deliver original response
