"""
Simple, transparent evaluation script for the Agentic Insurance Policy & Claims Assistant.
Measures:
1. Retrieval Relevance (whether expected keywords appear in top-4 retrieved chunks)
2. Answer Correctness (whether expected facts appear in the generated answer)
3. Groundedness (simple Gemini-based verification that the answer is supported by context)
4. Tool Selection Accuracy (whether the agent selected the expected tool(s))
5. Missing Information Handling (whether the system refuses to invent unavailable facts)
6. Response Latency (seconds per query)
"""

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import SAMPLE_DOCS_DIR, get_gemini_api_key
from database.database import init_db
from indexing import create_vector_store, extract_segments_from_file
from retrieval import generate_answer_rag_stream, get_chat_model, extract_text
from agent.agent import run_claim_agent


class _LocalFileWrapper:
    """Wraps a local file path to mimic Streamlit's UploadedFile interface."""

    def __init__(self, path: str):
        self.name = os.path.basename(path)
        self.size = os.path.getsize(path)
        self._file = open(path, "rb")

    def seek(self, pos: int, whence: int = 0):
        return self._file.seek(pos, whence)

    def tell(self):
        return self._file.tell()

    def read(self, n: int = -1):
        return self._file.read(n)

    def __getattr__(self, name):
        return getattr(self._file, name)

    def close(self):
        self._file.close()


def _build_sample_vector_store(api_key: str):
    """Builds an in-memory FAISS index from all DOCX/PDF files in sample_docs/."""
    all_segments: List[Dict[str, Any]] = []
    if not os.path.exists(SAMPLE_DOCS_DIR):
        return None
    for fname in sorted(os.listdir(SAMPLE_DOCS_DIR)):
        if fname.lower().endswith((".docx", ".pdf")):
            fpath = os.path.join(SAMPLE_DOCS_DIR, fname)
            wrapper = _LocalFileWrapper(fpath)
            try:
                segs = extract_segments_from_file(wrapper)
                all_segments.extend(segs)
            finally:
                wrapper.close()
    if not all_segments:
        return None
    return create_vector_store(
        text=all_segments,
        doc_name="sample_insurance_policies",
        api_key=api_key,
    )


def _check_groundedness(answer: str, context: str, api_key: str) -> bool:
    """Uses Gemini Flash as a lightweight groundedness check (YES/NO)."""
    prompt = (
        "Check if the Assistant Answer is fully supported by the Context (or correctly states "
        "that the information is not available in the context). "
        "Reply with ONLY 'YES' or 'NO'.\n\n"
        f"Context:\n{context[:3000]}\n\n"
        f"Assistant Answer:\n{answer}\n\n"
        "Supported (YES or NO):"
    )
    try:
        llm = get_chat_model(api_key=api_key, streaming=False)
        resp = extract_text(llm.invoke(prompt).content).strip().upper()
        return resp.startswith("YES")
    except Exception:
        return False


def run_evaluation(
    api_key: Optional[str] = None,
    test_cases_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs all test cases and returns summary metrics + per-case results."""
    key = get_gemini_api_key(api_key)
    if not key:
        return {"error": "GEMINI_API_KEY is not set."}

    init_db()

    if not test_cases_path:
        test_cases_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "test_cases.json"
        )

    with open(test_cases_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    vector_store = _build_sample_vector_store(key)
    if vector_store is None:
        return {"error": "No sample documents found in sample_docs/ to evaluate RAG."}

    results: List[Dict[str, Any]] = []
    retrieval_scores: List[bool] = []
    correctness_scores: List[bool] = []
    groundedness_scores: List[bool] = []
    tool_scores: List[bool] = []
    missing_scores: List[bool] = []
    latencies: List[float] = []

    for idx, tc in enumerate(test_cases, start=1):
        tc_id = tc["id"]
        category = tc["category"]
        query = tc["query"]
        print(f"  [{idx}/{len(test_cases)}] Running {tc_id} ({category})...", flush=True)
        start = time.perf_counter()

        if category in ("rag_qa", "missing_info"):
            stream, _, sources = generate_answer_rag_stream(
                user_query=query,
                vector_store=vector_store,
                chat_history=[],
                api_key=key,
            )
            answer = "".join(stream)
            latency = round(time.perf_counter() - start, 3)
            latencies.append(latency)

            combined_ctx = " ".join(s["content"] for s in sources).lower()
            ans_lower = answer.lower()

            # Retrieval relevance
            if not tc["expect_missing"]:
                ret_ok = any(
                    kw.lower() in combined_ctx for kw in tc["expected_retrieval_keywords"]
                )
                retrieval_scores.append(ret_ok)
            else:
                ret_ok = None

            # Answer correctness / missing info handling
            ans_ok = any(
                kw.lower() in ans_lower for kw in tc["expected_answer_keywords"]
            )
            if tc["expect_missing"]:
                missing_scores.append(ans_ok)
            else:
                correctness_scores.append(ans_ok)

            # Groundedness
            grounded = _check_groundedness(answer, combined_ctx, key)
            groundedness_scores.append(grounded)

            results.append(
                {
                    "id": tc_id,
                    "category": category,
                    "passed": bool(ans_ok and grounded and (ret_ok is not False)),
                    "retrieval_ok": ret_ok,
                    "answer_ok": ans_ok,
                    "grounded": grounded,
                    "tool_ok": None,
                    "latency_s": latency,
                    "preview": answer[:120].replace("\n", " "),
                }
            )

        elif category == "tool_selection":
            agent_out = run_claim_agent(user_request=query, api_key=key)
            latency = agent_out["latency_seconds"]
            latencies.append(latency)

            called_tools = [t["tool"] for t in agent_out["tool_trace"]]
            expected_tools = tc.get("expected_tools", [])
            if expected_tools:
                tool_ok = all(t in called_tools for t in expected_tools)
            else:
                tool_ok = len(called_tools) == 0

            tool_scores.append(tool_ok)
            ans_lower = (agent_out["final_response"] or "").lower()
            ans_ok = any(
                kw.lower() in ans_lower for kw in tc["expected_answer_keywords"]
            )
            correctness_scores.append(ans_ok)

            results.append(
                {
                    "id": tc_id,
                    "category": category,
                    "passed": bool(tool_ok and ans_ok),
                    "retrieval_ok": None,
                    "answer_ok": ans_ok,
                    "grounded": None,
                    "tool_ok": tool_ok,
                    "latency_s": latency,
                    "preview": f"Tools: {called_tools} | {agent_out['final_response'][:90]}",
                }
            )

    def pct(vals: List[bool]) -> float:
        return round((sum(vals) / len(vals)) * 100, 1) if vals else 0.0

    summary = {
        "total_cases": len(test_cases),
        "retrieval_relevance_pct": pct(retrieval_scores),
        "answer_correctness_pct": pct(correctness_scores),
        "groundedness_pct": pct(groundedness_scores),
        "tool_selection_pct": pct(tool_scores),
        "missing_info_pct": pct(missing_scores),
        "avg_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
    }
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    print("Running Agentic Insurance Assistant Evaluation...")
    report = run_evaluation()
    if "error" in report:
        print(f"Evaluation failed: {report['error']}")
        sys.exit(1)

    print("\n=== SUMMARY ===")
    for k, v in report["summary"].items():
        print(f"  {k}: {v}")

    print("\n=== PER-CASE RESULTS ===")
    for r in report["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['id']} ({r['category']}) | {r['latency_s']}s | {r['preview']}")
