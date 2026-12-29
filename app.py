"""
Agentic Insurance Policy & Claims Assistant (Streamlit Application)
Extends the Conversational RAG Document Chatbot with:
  Page 1: Document Chat (preserved RAG + source/page citations)
  Page 2: Claim Assistant (Gemini native function calling + 3 Python tools)
  Page 3: Human Review (human-in-the-loop claim review & status updates in SQLite)
  Page 4: Evaluation (live RAG & agent evaluation runner)
"""

import json
import os
import shutil
import time
import uuid
import streamlit as st

from config import (
    APP_TITLE,
    CHATS_DIR,
    DEMO_DISCLAIMER,
    INDEXES_BASE_DIR,
    REVIEW_STATUSES,
    get_gemini_api_key,
)
from indexing import (
    create_vector_store,
    extract_segments_from_file,
    load_vector_store,
    save_vector_store,
)
from retrieval import (
    format_context_with_citations,
    generate_answer_rag_stream,
    retrieve_relevant_chunks_with_sources,
)
from database.database import (
    init_db,
    list_all_policies,
    list_claim_reviews,
    save_claim_review,
    update_claim_review_status,
)
from database.sample_data import ALL_DEMO_DOCUMENTS, DEMO_CLAIM_REQUIREMENTS
from agent.agent import run_claim_agent
from utils.validators import (
    format_safe_error,
    sanitize_chat_id,
    validate_user_query,
)

# Initialize database & API key
init_db()
active_api_key = get_gemini_api_key()

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, clean styling preserved from original app
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .doc-badge {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #a5b4fc;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 500;
        display: inline-block;
        max-width: 360px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        vertical-align: middle;
    }
    .demo-banner {
        background: rgba(30, 58, 138, 0.25);
        border: 1px solid rgba(59, 130, 246, 0.3);
        color: #bfdbfe;
        padding: 8px 14px;
        border-radius: 8px;
        font-size: 0.82rem;
        margin-bottom: 1rem;
    }
    .empty-state {
        border: 1px dashed rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 2rem 1.5rem;
        text-align: center;
        color: #94a3b8;
        margin-top: 1.5rem;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 500;
    }
    .stChatMessage {
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Chat Persistence Helpers (Preserved from original app)
# ---------------------------------------------------------------------------

def list_saved_chats():
    """Lists all saved chat sessions sorted by modification time (most recent first)."""
    if not os.path.exists(CHATS_DIR):
        return []
    chat_files = [f for f in os.listdir(CHATS_DIR) if f.endswith(".json")]
    chats = []
    for f in chat_files:
        path = os.path.join(CHATS_DIR, f)
        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
                mtime = os.path.getmtime(path)
                chats.append(
                    {
                        "id": data.get("id", f.replace(".json", "")),
                        "title": data.get("title", "Untitled Chat"),
                        "doc_name": data.get("doc_name", "No document"),
                        "mtime": mtime,
                    }
                )
        except Exception:
            continue
    chats.sort(key=lambda x: x["mtime"], reverse=True)
    return chats


def save_chat_to_disk(chat_id: str, title: str, doc_name: str, messages: list):
    """Saves conversation data and messages to JSON file."""
    safe_id = sanitize_chat_id(chat_id)
    filepath = os.path.join(CHATS_DIR, f"{safe_id}.json")
    data = {
        "id": safe_id,
        "title": title,
        "doc_name": doc_name,
        "messages": messages,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_chat_from_disk(chat_id: str):
    """Loads chat conversation data from JSON file."""
    try:
        safe_id = sanitize_chat_id(chat_id)
    except ValueError:
        return None
    filepath = os.path.join(CHATS_DIR, f"{safe_id}.json")
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def delete_chat(chat_id: str):
    """Deletes chat JSON and its persisted vector index."""
    try:
        safe_id = sanitize_chat_id(chat_id)
    except ValueError:
        return
    filepath = os.path.join(CHATS_DIR, f"{safe_id}.json")
    if os.path.exists(filepath):
        os.remove(filepath)
    index_path = os.path.join(INDEXES_BASE_DIR, safe_id)
    if os.path.exists(index_path):
        shutil.rmtree(index_path, ignore_errors=True)


def init_new_chat():
    """Initializes a fresh chat state."""
    new_id = f"chat_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    st.session_state.chat_id = new_id
    st.session_state.chat_title = "New Conversation"
    st.session_state.doc_name = None
    st.session_state.messages = []
    st.session_state.vector_store = None


if "chat_id" not in st.session_state:
    init_new_chat()


# ---------------------------------------------------------------------------
# Sidebar Navigation & Document Uploader
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ **Insurance AI Assistant**")
    if active_api_key:
        st.caption("🟢 Gemini API Key configured")
    else:
        st.caption("🔴 Gemini API Key missing in `.env`")
    page = st.radio(
        "Navigation",
        options=["Document Chat", "Claim Assistant", "Human Review", "Evaluation"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Document uploader available across Document Chat & Claim Assistant
    st.markdown("#### 📄 **Policy Document Upload**")
    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx", "doc"],
        help="Upload a sample insurance policy document for RAG & clause lookup.",
        key=f"uploader_{st.session_state.chat_id}",
    )

    if uploaded_file is not None and (st.session_state.doc_name != uploaded_file.name):
        if not active_api_key:
            st.error("`GEMINI_API_KEY` is empty in `.env`. Please set it and restart.")
        else:
            with st.spinner("Extracting text and building FAISS index..."):
                try:
                    segments = extract_segments_from_file(uploaded_file)
                    vector_store = create_vector_store(
                        text=segments,
                        doc_name=uploaded_file.name,
                        api_key=active_api_key,
                    )
                    save_vector_store(vector_store, st.session_state.chat_id)

                    st.session_state.vector_store = vector_store
                    st.session_state.doc_name = uploaded_file.name

                    if st.session_state.chat_title == "New Conversation":
                        st.session_state.chat_title = uploaded_file.name.rsplit(".", 1)[0]

                    save_chat_to_disk(
                        chat_id=st.session_state.chat_id,
                        title=st.session_state.chat_title,
                        doc_name=st.session_state.doc_name,
                        messages=st.session_state.messages,
                    )
                    st.success(f"Indexed: **{uploaded_file.name}** ({len(segments)} section(s)/page(s))")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing Error: {format_safe_error(exc)}")

    if page == "Document Chat":
        st.markdown("---")
        if st.button("➕ **New Chat**", use_container_width=True, type="primary"):
            init_new_chat()
            st.rerun()

        st.markdown("#### 🕒 **Chat History**")
        saved_chats = list_saved_chats()
        if not saved_chats:
            st.caption("No saved conversations yet.")
        else:
            for chat in saved_chats:
                col1, col2 = st.columns([0.82, 0.18])
                is_active = chat["id"] == st.session_state.chat_id
                btn_label = f"💬 {chat['title'][:20]}" + ("..." if len(chat["title"]) > 20 else "")
                with col1:
                    if st.button(
                        btn_label,
                        key=f"select_{chat['id']}",
                        type="secondary" if not is_active else "primary",
                        use_container_width=True,
                    ):
                        if not is_active:
                            data = load_chat_from_disk(chat["id"])
                            if data:
                                st.session_state.chat_id = data["id"]
                                st.session_state.chat_title = data.get("title", "Conversation")
                                st.session_state.doc_name = data.get("doc_name")
                                st.session_state.messages = data.get("messages", [])
                                st.session_state.vector_store = load_vector_store(
                                    chat["id"], api_key=active_api_key
                                )
                                st.rerun()
                with col2:
                    if st.button("🗑️", key=f"del_{chat['id']}", help="Delete chat"):
                        delete_chat(chat["id"])
                        if is_active:
                            init_new_chat()
                        st.rerun()


# Global Demo Disclaimer (compact bar)
st.markdown(f"<div class='demo-banner'>ℹ️ {DEMO_DISCLAIMER}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 1: Document Chat (Preserved RAG + Source References)
# ---------------------------------------------------------------------------

def render_sources_expander(sources: list):
    if not sources:
        return
    with st.expander(f"📚 Retrieved Sources ({len(sources)} passages)"):
        for idx, src in enumerate(sources, start=1):
            loc = src.get("source", "Document")
            if src.get("page") is not None:
                loc += f" — Page {src['page']}"
            if src.get("section"):
                loc += f" — Section: {src['section']}"
            st.markdown(f"**[{idx}] {loc}**")
            st.caption(src.get("content", "")[:450] + ("..." if len(src.get("content", "")) > 450 else ""))


if page == "Document Chat":
    col_title, col_badge = st.columns([0.7, 0.3])
    with col_title:
        st.subheader(st.session_state.chat_title)
    with col_badge:
        if st.session_state.doc_name:
            st.markdown(
                f"<div style='text-align: right;'><span class='doc-badge'>📄 {st.session_state.doc_name}</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='text-align: right;'><span style='color: #94a3b8; font-size: 0.85rem;'>No document attached</span></div>",
                unsafe_allow_html=True,
            )

    if not st.session_state.messages:
        st.markdown(
            """
            <div class='empty-state'>
                <h4 style='color:#e2e8f0; margin-bottom:0.4rem;'>Ask questions about your uploaded policy document</h4>
                <p style='margin:0;'>Upload a PDF or DOCX in the sidebar (or try <code>sample_docs/Sample_Motor_Policy_Demo.docx</code>), then ask a question below.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources_expander(msg["sources"])

    user_query = st.chat_input("Ask a question about your uploaded insurance document...")

    if user_query:
        if not active_api_key:
            st.error("`GEMINI_API_KEY` is empty in `.env`. Please add your key and restart.")
            st.stop()

        ok, cleaned_or_err = validate_user_query(user_query)
        if not ok:
            st.warning(cleaned_or_err)
            st.stop()

        if not st.session_state.vector_store:
            loaded_vs = load_vector_store(st.session_state.chat_id, api_key=active_api_key)
            if loaded_vs:
                st.session_state.vector_store = loaded_vs
            else:
                st.warning("Please upload a PDF or DOCX document in the sidebar first.")
                st.stop()

        with st.chat_message("user"):
            st.markdown(cleaned_or_err)

        st.session_state.messages.append({"role": "user", "content": cleaned_or_err})

        if st.session_state.chat_title == "New Conversation":
            st.session_state.chat_title = cleaned_or_err[:35] + (
                "..." if len(cleaned_or_err) > 35 else ""
            )

        retrieved_sources = []
        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating grounded answer..."):
                try:
                    prior_history = st.session_state.messages[:-1]
                    stream, standalone_q, retrieved_sources = generate_answer_rag_stream(
                        user_query=cleaned_or_err,
                        vector_store=st.session_state.vector_store,
                        chat_history=prior_history,
                        api_key=active_api_key,
                    )
                    response_text = st.write_stream(stream)
                    render_sources_expander(retrieved_sources)
                except Exception as exc:
                    response_text = f"⚠️ Error: {format_safe_error(exc)}"
                    st.error(response_text)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response_text,
                "sources": retrieved_sources,
            }
        )
        save_chat_to_disk(
            chat_id=st.session_state.chat_id,
            title=st.session_state.chat_title,
            doc_name=st.session_state.doc_name,
            messages=st.session_state.messages,
        )
        st.rerun()


# ---------------------------------------------------------------------------
# PAGE 2: Claim Assistant (Gemini Function Calling + 3 Tools)
# ---------------------------------------------------------------------------

elif page == "Claim Assistant":
    st.header("🤖 Agentic Claim Assistant")
    st.caption(
        "Uses Gemini native function calling to look up dummy policy details, "
        "check demo claim documents, and generate a preliminary claim summary."
    )

    with st.expander("📋 View Available Dummy Policy IDs (for Demo Testing)"):
        policies = list_all_policies()
        st.table(policies)

    with st.form("claim_assistant_form"):
        col1, col2 = st.columns(2)
        with col1:
            policy_id = st.text_input("Dummy Policy ID", value="POL-1001", max_chars=30)
        with col2:
            claim_type = st.selectbox(
                "Demo Claim Type",
                options=list(DEMO_CLAIM_REQUIREMENTS.keys()),
            )

        incident_desc = st.text_area(
            "Incident Description",
            placeholder="Describe what happened, when it occurred, and any relevant details...",
            height=100,
        )

        submitted_docs = st.multiselect(
            "Submitted Documents",
            options=ALL_DEMO_DOCUMENTS,
            default=["Signed Claim Form", "Driving License Copy"],
            help="Select the documents provided by the claimant.",
        )

        use_uploaded_doc = st.checkbox(
            "Also retrieve relevant clauses from currently uploaded policy document (if attached)",
            value=True,
        )

        run_btn = st.form_submit_button("Run Claim Assistant Agent", type="primary")

    if run_btn:
        if not active_api_key:
            st.error("`GEMINI_API_KEY` is empty in `.env`.")
            st.stop()

        ok, incident_or_err = validate_user_query(incident_desc)
        if not ok:
            st.warning(f"Incident Description: {incident_or_err}")
            st.stop()

        retrieved_clauses = ""
        if use_uploaded_doc and st.session_state.vector_store is not None:
            clause_query = f"{claim_type} coverage exclusions documents {incident_or_err}"
            sources = retrieve_relevant_chunks_with_sources(
                clause_query, st.session_state.vector_store, top_k=3
            )
            retrieved_clauses = format_context_with_citations(sources)

        agent_prompt = (
            f"Please perform a preliminary claim assessment for:\n"
            f"- Policy ID: {policy_id.strip()}\n"
            f"- Claim Type: {claim_type}\n"
            f"- Incident Description: {incident_or_err}\n"
            f"- Submitted Documents: {submitted_docs}\n\n"
            f"Use your tools to:\n"
            f"1. Look up the policy details.\n"
            f"2. Check document completeness for '{claim_type}'.\n"
            f"3. Generate a structured claim summary using the actual tool outputs and any retrieved policy clauses."
        )

        with st.spinner("Running Gemini agent and executing Python tools..."):
            result = run_claim_agent(
                user_request=agent_prompt,
                retrieved_clauses=retrieved_clauses,
                api_key=active_api_key,
            )

        if result["error"]:
            st.error(result["error"])
        else:
            st.success(f"Completed in {result['latency_seconds']}s")
            st.markdown("### 📝 Agent Assessment")
            st.markdown(result["final_response"])

            # Show tool execution trace for explainability
            with st.expander(f"🔧 Tool Execution Trace ({len(result['tool_trace'])} tool call(s))"):
                for item in result["tool_trace"]:
                    st.markdown(f"**Step {item['step']}: `{item['tool']}`**")
                    st.json({"arguments": item["args"], "output": item["result"]})

            # Extract structured outputs for Human Review persistence
            doc_check = result["tool_outputs"].get("check_claim_documents", {})
            summary_out = result["tool_outputs"].get("generate_claim_summary", {})
            missing_docs = doc_check.get("missing_documents", [])
            review_flags = summary_out.get("information_requiring_further_review", [])

            # Always save preliminary assessments for human review visibility
            case_id = f"CASE-{int(time.time())}-{uuid.uuid4().hex[:4].upper()}"
            initial_status = (
                "Pending Review"
                if (missing_docs or review_flags or not summary_out.get("policy_found", True))
                else "Pending Review"
            )
            observations = (
                " | ".join(review_flags)
                if review_flags
                else "All demo-required documents submitted; awaiting human verification."
            )

            save_claim_review(
                case_id=case_id,
                policy_id=policy_id.strip().upper(),
                claim_type=claim_type,
                incident_description=incident_or_err,
                submitted_docs=submitted_docs,
                missing_docs=missing_docs,
                policy_clauses=retrieved_clauses or "No policy document attached.",
                claim_summary=result["final_response"],
                system_observations=observations,
                review_status=initial_status,
            )
            st.info(
                f"Case **{case_id}** saved to the **Human Review** queue with status `{initial_status}`."
            )


# ---------------------------------------------------------------------------
# PAGE 3: Human Review (Human-in-the-Loop)
# ---------------------------------------------------------------------------

elif page == "Human Review":
    st.header("👩‍⚖️ Human-in-the-Loop Claim Review")
    st.caption(
        "The AI never approves or rejects claims. Human reviewers inspect missing documents, "
        "policy references, and system observations, then update the review status."
    )

    cases = list_claim_reviews()
    if not cases:
        st.info("No claim cases saved yet. Run a case in **Claim Assistant** first.")
    else:
        status_filter = st.selectbox(
            "Filter by Review Status",
            options=["All"] + REVIEW_STATUSES,
        )
        filtered = (
            cases
            if status_filter == "All"
            else [c for c in cases if c["review_status"] == status_filter]
        )

        st.write(f"Showing **{len(filtered)}** of **{len(cases)}** case(s).")

        for case in filtered:
            title = f"{case['case_id']} | {case['policy_id']} | {case['claim_type']} — [{case['review_status']}]"
            with st.expander(title):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**Policy ID:** `{case['policy_id']}`")
                    st.markdown(f"**Claim Type:** {case['claim_type']}")
                    st.markdown(f"**Created:** {case['created_at']} UTC")
                with col_b:
                    st.markdown(f"**Current Status:** `{case['review_status']}`")
                    st.markdown(f"**Submitted Docs:** {', '.join(case['submitted_docs']) or 'None'}")
                    st.markdown(
                        f"**Missing Docs:** {', '.join(case['missing_docs']) or 'None'}"
                    )

                st.markdown("**Incident Description:**")
                st.write(case["incident_description"])

                st.markdown("**System Observations:**")
                st.warning(case["system_observations"])

                st.markdown("**Relevant Policy References:**")
                st.text(case["policy_clauses"][:1200])

                st.markdown("**Generated Claim Summary:**")
                st.markdown(case["claim_summary"])

                with st.form(f"review_form_{case['case_id']}"):
                    new_status = st.selectbox(
                        "Update Review Status",
                        options=REVIEW_STATUSES,
                        index=REVIEW_STATUSES.index(case["review_status"])
                        if case["review_status"] in REVIEW_STATUSES
                        else 0,
                    )
                    notes = st.text_area(
                        "Reviewer Notes",
                        value=case.get("reviewer_notes", ""),
                        placeholder="Add human reviewer observations or follow-up instructions...",
                    )
                    if st.form_submit_button("Save Review Decision"):
                        update_claim_review_status(case["case_id"], new_status, notes)
                        st.success(f"Updated {case['case_id']} to '{new_status}'.")
                        st.rerun()


# ---------------------------------------------------------------------------
# PAGE 4: Evaluation
# ---------------------------------------------------------------------------

elif page == "Evaluation":
    st.header("📊 Basic AI Evaluation")
    st.caption(
        "Evaluates retrieval relevance, answer correctness, groundedness, "
        "tool selection accuracy, missing-information handling, and response latency "
        "using the verified test suite in `evaluation/test_cases.json`."
    )

    if st.button("▶️ Run Evaluation Suite", type="primary"):
        if not active_api_key:
            st.error("`GEMINI_API_KEY` is empty in `.env`.")
            st.stop()

        from evaluation.evaluate import run_evaluation

        with st.spinner("Running evaluation against sample documents and Gemini..."):
            report = run_evaluation(api_key=active_api_key)

        if "error" in report:
            st.error(report["error"])
        else:
            summary = report["summary"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Retrieval Relevance", f"{summary['retrieval_relevance_pct']}%")
            m2.metric("Answer Correctness", f"{summary['answer_correctness_pct']}%")
            m3.metric("Groundedness", f"{summary['groundedness_pct']}%")

            m4, m5, m6 = st.columns(3)
            m4.metric("Tool Selection Accuracy", f"{summary['tool_selection_pct']}%")
            m5.metric("Missing Info Handling", f"{summary['missing_info_pct']}%")
            m6.metric("Avg Response Latency", f"{summary['avg_latency_seconds']}s")

            st.markdown("### Detailed Test Case Results")
            st.dataframe(report["results"], use_container_width=True)
