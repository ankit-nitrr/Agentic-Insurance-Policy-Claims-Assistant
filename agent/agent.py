"""
Simple, explainable Gemini native function-calling agent loop.

How it works:
1. Receives a user request (and optional retrieved policy clauses from FAISS).
2. Calls Gemini (`gemini-flash-latest`) with the tool declarations.
3. If Gemini requests one or more tool calls, Python validates the arguments
   with Pydantic, executes the whitelisted tool(s), and sends the JSON result
   back to Gemini as a `function_response`.
4. Repeats until Gemini produces a final natural-language response or reaches
   `MAX_AGENT_TOOL_STEPS`.
"""

import time
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types

from config import (
    FALLBACK_CHAT_MODELS,
    MAX_AGENT_TOOL_STEPS,
    REQUEST_TIMEOUT_SECONDS,
    TEMPERATURE,
    get_gemini_api_key,
)
from agent.prompts import AGENT_SYSTEM_PROMPT
from agent.tools import execute_tool, get_gemini_tools
from utils.validators import format_safe_error


def run_claim_agent(
    user_request: str,
    retrieved_clauses: str = "",
    api_key: Optional[str] = None,
    max_steps: int = MAX_AGENT_TOOL_STEPS,
) -> Dict[str, Any]:
    """
    Runs the Gemini native function-calling loop for a user request.

    Returns:
        {
            "final_response": str,
            "tool_trace": List[Dict[str, Any]],
            "tool_outputs": Dict[str, Any],
            "latency_seconds": float,
            "error": Optional[str],
        }
    """
    start_time = time.perf_counter()
    key = get_gemini_api_key(api_key)
    if not key:
        return {
            "final_response": "",
            "tool_trace": [],
            "tool_outputs": {},
            "latency_seconds": 0.0,
            "error": "Gemini API Key not found. Please set GEMINI_API_KEY in your .env file.",
        }

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
    )
    tools = get_gemini_tools()

    # Frame any retrieved document text as untrusted data
    prompt_parts = [user_request.strip()]
    if retrieved_clauses and retrieved_clauses.strip():
        prompt_parts.append(
            "<retrieved_policy_clauses>\n"
            f"{retrieved_clauses.strip()}\n"
            "</retrieved_policy_clauses>"
        )
    full_prompt = "\n\n".join(prompt_parts)

    contents: List[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=full_prompt)])
    ]

    tool_trace: List[Dict[str, Any]] = []
    tool_outputs: Dict[str, Any] = {}

    try:
        for step in range(1, max_steps + 1):
            response = None
            last_exc = None
            for candidate_model in FALLBACK_CHAT_MODELS:
                try:
                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=AGENT_SYSTEM_PROMPT,
                            tools=tools,
                            temperature=TEMPERATURE,
                            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                disable=True
                            ),
                        ),
                    )
                    break
                except Exception as model_exc:
                    last_exc = model_exc
                    continue
            if response is None and last_exc is not None:
                raise last_exc

            function_calls = response.function_calls or []
            if not function_calls:
                # Gemini finished and returned a final text answer
                final_text = (response.text or "").strip()
                if not final_text:
                    final_text = "Agent completed without generating a text response."
                return {
                    "final_response": final_text,
                    "tool_trace": tool_trace,
                    "tool_outputs": tool_outputs,
                    "latency_seconds": round(time.perf_counter() - start_time, 3),
                    "error": None,
                }

            # Record the model's function-call turn in conversation history
            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            # Execute each requested tool and collect function responses
            response_parts: List[types.Part] = []
            for fc in function_calls:
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                result = execute_tool(tool_name, tool_args)

                tool_trace.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result,
                    }
                )
                tool_outputs[tool_name] = result

                response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": result},
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))

        # Safety fallback if max_steps was reached
        return {
            "final_response": (
                "Reached maximum tool-calling steps. Please review the collected tool outputs below."
            ),
            "tool_trace": tool_trace,
            "tool_outputs": tool_outputs,
            "latency_seconds": round(time.perf_counter() - start_time, 3),
            "error": None,
        }

    except Exception as exc:
        return {
            "final_response": "",
            "tool_trace": tool_trace,
            "tool_outputs": tool_outputs,
            "latency_seconds": round(time.perf_counter() - start_time, 3),
            "error": format_safe_error(exc),
        }
