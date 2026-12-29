"""
Python tools for the Agentic Insurance Policy & Claims Assistant.
Each tool uses Pydantic for strict input validation and returns structured
dictionaries for Gemini function calling and the Streamlit UI.
"""

from typing import Any, Callable, Dict, List
from pydantic import BaseModel, Field, ValidationError
from google.genai import types

from database.database import get_policy_by_id
from database.sample_data import DEMO_CLAIM_REQUIREMENTS
from utils.validators import validate_policy_id


# ---------------------------------------------------------------------------
# Pydantic Input Schemas
# ---------------------------------------------------------------------------

class PolicyLookupInput(BaseModel):
    policy_id: str = Field(
        ...,
        description="The dummy insurance policy ID to look up, e.g., 'POL-1001'.",
    )


class ClaimDocumentCheckInput(BaseModel):
    claim_type: str = Field(
        ...,
        description=(
            "The demo claim type, e.g., 'Motor Accident', 'Motor Theft', "
            "'Health Hospitalization', or 'Home Burglary / Theft'."
        ),
    )
    submitted_documents: List[str] = Field(
        default_factory=list,
        description="List of document names submitted by the user.",
    )


class ClaimSummaryInput(BaseModel):
    policy_id: str = Field(..., description="The dummy policy ID, e.g., 'POL-1001'.")
    claim_type: str = Field(..., description="The demo claim type.")
    incident_description: str = Field(
        ..., description="Brief description of the incident reported by the user."
    )
    submitted_documents: List[str] = Field(
        default_factory=list, description="Documents submitted by the user."
    )
    missing_documents: List[str] = Field(
        default_factory=list, description="Documents identified as missing."
    )
    relevant_policy_clauses: str = Field(
        default="",
        description="Relevant policy clauses retrieved from uploaded documents, if any.",
    )


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------

def lookup_policy_details(policy_id: str) -> Dict[str, Any]:
    """
    Tool A: Policy Details Lookup.
    Retrieves dummy policy information from SQLite by policy_id.
    Validates input format and handles missing/invalid IDs gracefully.
    """
    is_valid, result = validate_policy_id(policy_id)
    if not is_valid:
        return {
            "found": False,
            "policy_id": policy_id,
            "error": result,
        }

    normalized_id = result
    record = get_policy_by_id(normalized_id)
    if not record:
        return {
            "found": False,
            "policy_id": normalized_id,
            "error": f"No dummy policy record found for Policy ID '{normalized_id}'.",
        }

    return {
        "found": True,
        "policy": record,
        "note": "Retrieved from local demonstration SQLite database (dummy data only).",
    }


def check_claim_documents(
    claim_type: str, submitted_documents: List[str]
) -> Dict[str, Any]:
    """
    Tool B: Claim Document Completeness Checker.
    Compares submitted documents against explicitly defined DEMO rules for the claim type.
    Clearly distinguishes document completeness from claim approval.
    """
    cleaned_type = (claim_type or "").strip()
    matched_key = None
    for key in DEMO_CLAIM_REQUIREMENTS:
        if key.lower() == cleaned_type.lower():
            matched_key = key
            break

    if not matched_key:
        return {
            "valid_claim_type": False,
            "claim_type": cleaned_type,
            "error": (
                f"Unknown demo claim type '{cleaned_type}'. "
                f"Available demo claim types: {', '.join(DEMO_CLAIM_REQUIREMENTS.keys())}."
            ),
        }

    required_docs = DEMO_CLAIM_REQUIREMENTS[matched_key]
    submitted_clean = [d.strip() for d in (submitted_documents or []) if d and d.strip()]
    submitted_lower = {d.lower() for d in submitted_clean}

    missing_docs = [
        req for req in required_docs if req.lower() not in submitted_lower
    ]
    matched_docs = [
        req for req in required_docs if req.lower() in submitted_lower
    ]

    is_complete = len(missing_docs) == 0
    return {
        "valid_claim_type": True,
        "is_demo_rule": True,
        "claim_type": matched_key,
        "required_documents": required_docs,
        "submitted_documents": submitted_clean,
        "matched_required_documents": matched_docs,
        "missing_documents": missing_docs,
        "is_complete": is_complete,
        "completeness_note": (
            "All demo-required documents are present. Note: Document completeness does NOT "
            "mean claim approval; a human reviewer must still evaluate policy terms and facts."
            if is_complete
            else "Some demo-required documents are missing. Flagged for follow-up / human review. "
            "Document completeness is separate from claim approval."
        ),
    }


def generate_claim_summary(
    policy_id: str,
    claim_type: str,
    incident_description: str,
    submitted_documents: List[str],
    missing_documents: List[str],
    relevant_policy_clauses: str = "",
) -> Dict[str, Any]:
    """
    Tool C: Claim Summary Generator.
    Creates a structured claim summary using actual retrieved policy data and document checks,
    flagging any items requiring human review.
    """
    policy_lookup = lookup_policy_details(policy_id)
    policy_info = policy_lookup.get("policy") if policy_lookup.get("found") else None

    review_flags: List[str] = []
    if not policy_info:
        review_flags.append(
            f"Policy '{policy_id}' was not found or has an invalid format."
        )
    else:
        status = policy_info.get("policy_status", "").lower()
        if status != "active":
            review_flags.append(
                f"Policy status is '{policy_info.get('policy_status')}' (not Active)."
            )

    if missing_documents:
        review_flags.append(
            f"Missing {len(missing_documents)} demo-required document(s): {', '.join(missing_documents)}."
        )

    if not incident_description or len(incident_description.strip()) < 15:
        review_flags.append("Incident description is brief or incomplete.")

    clauses_text = (relevant_policy_clauses or "").strip()
    if not clauses_text:
        clauses_text = "No policy document uploaded or no matching clauses retrieved."
        review_flags.append("No policy document clauses retrieved for verification.")

    requires_human_review = len(review_flags) > 0

    summary_dict = {
        "policy_id": policy_id.strip().upper(),
        "policy_found": bool(policy_info),
        "policy_type": policy_info["policy_type"] if policy_info else "Unavailable",
        "policy_status": policy_info["policy_status"] if policy_info else "Unavailable",
        "coverage_period": policy_info["coverage_period"] if policy_info else "Unavailable",
        "claim_type": claim_type,
        "incident_description": incident_description.strip(),
        "submitted_documents": submitted_documents,
        "missing_documents": missing_documents,
        "relevant_policy_clauses": clauses_text,
        "information_requiring_further_review": review_flags,
        "requires_human_review": requires_human_review,
        "disclaimer": (
            "Preliminary demonstration summary only. The AI does not approve or reject claims."
        ),
    }
    return summary_dict


# ---------------------------------------------------------------------------
# Whitelisted Tool Registry & Gemini Function Declarations
# ---------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, tuple[type[BaseModel], Callable[..., Dict[str, Any]]]] = {
    "lookup_policy_details": (PolicyLookupInput, lookup_policy_details),
    "check_claim_documents": (ClaimDocumentCheckInput, check_claim_documents),
    "generate_claim_summary": (ClaimSummaryInput, generate_claim_summary),
}


def execute_tool(tool_name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safely validates arguments with Pydantic and executes a whitelisted tool.
    Never allows arbitrary code execution.
    """
    if tool_name not in TOOL_REGISTRY:
        return {"error": f"Tool '{tool_name}' is not registered or allowed."}

    schema_cls, func = TOOL_REGISTRY[tool_name]
    try:
        validated = schema_cls(**(raw_args or {}))
        return func(**validated.model_dump())
    except ValidationError as exc:
        return {"error": f"Invalid arguments for '{tool_name}': {exc.errors()}"}
    except Exception as exc:
        return {"error": f"Tool execution error in '{tool_name}': {exc}"}


def get_gemini_tools() -> List[types.Tool]:
    """Returns native Gemini FunctionDeclaration tool definitions."""
    declarations = [
        types.FunctionDeclaration(
            name="lookup_policy_details",
            description=(
                "Look up dummy insurance policy details (customer ID, policy type, status, "
                "coverage period, category, limit) from the local database using a Policy ID."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "policy_id": types.Schema(
                        type=types.Type.STRING,
                        description="Dummy policy ID, e.g. POL-1001.",
                    )
                },
                required=["policy_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="check_claim_documents",
            description=(
                "Check whether submitted documents satisfy the demonstration document checklist "
                "for a given claim type, and list any missing documents. Does not determine claim approval."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "claim_type": types.Schema(
                        type=types.Type.STRING,
                        description="Demo claim type (e.g., 'Motor Accident', 'Motor Theft', 'Health Hospitalization', 'Home Burglary / Theft').",
                    ),
                    "submitted_documents": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="List of document names submitted by the claimant.",
                    ),
                },
                required=["claim_type", "submitted_documents"],
            ),
        ),
        types.FunctionDeclaration(
            name="generate_claim_summary",
            description=(
                "Generate a structured preliminary claim summary combining verified policy details, "
                "incident description, submitted/missing documents, and retrieved policy clauses, "
                "and flag items requiring human review."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "policy_id": types.Schema(
                        type=types.Type.STRING,
                        description="Dummy policy ID, e.g. POL-1001.",
                    ),
                    "claim_type": types.Schema(
                        type=types.Type.STRING,
                        description="Demo claim type.",
                    ),
                    "incident_description": types.Schema(
                        type=types.Type.STRING,
                        description="Description of the incident.",
                    ),
                    "submitted_documents": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Submitted document names.",
                    ),
                    "missing_documents": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Missing document names.",
                    ),
                    "relevant_policy_clauses": types.Schema(
                        type=types.Type.STRING,
                        description="Relevant policy clauses retrieved from uploaded documents.",
                    ),
                },
                required=[
                    "policy_id",
                    "claim_type",
                    "incident_description",
                    "submitted_documents",
                    "missing_documents",
                ],
            ),
        ),
    ]
    return [types.Tool(function_declarations=declarations)]
