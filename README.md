# 🛡️ Agentic Insurance Policy & Claims Assistant

An extension of the **Conversational RAG Document Chatbot** upgraded into an explainable **Agentic Insurance Policy & Claims Assistant** using Python, Streamlit, Google Gemini (`gemini-flash-latest` & `models/gemini-embedding-001`), FAISS, SQLite, and Pydantic.

> **Disclaimer:** This is a demonstration project using fictional sample insurance documents and dummy policy data. It is **not** an actual HDFC ERGO system. The AI never approves or rejects insurance claims; all claim decisions remain under human supervision.

---

## 🚀 Features

1. **Insurance Document RAG (Preserved & Enhanced)**
   - Upload `.pdf` or `.docx` policy documents.
   - Extracts text with page/section metadata, chunks via `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`), embeds with `models/gemini-embedding-001`, and persists FAISS indexes per conversation.
   - Reformulates follow-up questions (`contextualize_question`), retrieves top-4 passages, streams grounded answers, and displays retrieved source document names and page/section references.
   - Treats uploaded document text as untrusted data to mitigate prompt injection.

2. **Agentic AI & Native Gemini Function Calling**
   - Uses `google-genai` native function calling (`gemini-flash-latest`) with a bounded Python tool-calling loop (`agent/agent.py`).
   - Three Pydantic-validated Python tools (`agent/tools.py`):
     - `lookup_policy_details`: Queries dummy policy records from SQLite.
     - `check_claim_documents`: Compares submitted documents against demo claim checklists (explicitly distinguishing document completeness from claim approval).
     - `generate_claim_summary`: Builds a structured preliminary claim summary and flags missing/conflicting items for human review.

3. **Human-in-the-Loop Claim Review**
   - Saves preliminary assessments in SQLite (`data/insurance_assistant.db`).
   - Reviewers can inspect missing documents, policy references, and system observations, and update status (`Pending Review`, `Reviewed`, `More Information Required`, `Escalated`).

4. **Basic AI Evaluation**
   - 24-case manually verified test suite (`evaluation/test_cases.json`) and runner (`evaluation/evaluate.py`) measuring retrieval relevance, answer correctness, groundedness, tool selection accuracy, missing-info refusal, and response latency.

---

## 📁 Project Structure

```text
RAG/
├── app.py                     # 4-page Streamlit UI (Document Chat, Claim Assistant, Human Review, Evaluation)
├── config.py                  # Centralized configuration, paths, model names, limits, disclaimers
├── indexing.py                # PDF/DOCX extraction with page/section metadata, chunking, FAISS persistence
├── retrieval.py               # Query reformulation, top-4 FAISS retrieval with sources, streaming RAG
├── verify_rag.py              # System sanity-check script
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── agent/
│   ├── agent.py               # Gemini native function-calling loop
│   ├── tools.py               # 3 Pydantic-validated Python tools + Gemini declarations
│   └── prompts.py             # Agent system prompt with safety & untrusted-data guardrails
├── database/
│   ├── database.py            # SQLite schema & CRUD for policies and claim reviews
│   └── sample_data.py         # Dummy policies & demo claim document checklists
├── evaluation/
│   ├── test_cases.json        # 24 verified RAG & tool-calling test cases
│   └── evaluate.py            # Evaluation runner & metrics reporter
├── sample_docs/
│   ├── generate_sample_docs.py
│   ├── Sample_Motor_Policy_Demo.docx
│   └── Sample_Health_Policy_Demo.docx
└── utils/
    └── validators.py          # Input validation, path sanitization, API key redaction
```

---

## 🛠️ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Your API Key
Copy `.env.example` to `.env` and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Verify Setup
```bash
python verify_rag.py
```

### 4. Run the Streamlit App
```bash
streamlit run app.py
```

### 5. Run Evaluation (CLI or UI)
```bash
python evaluation/evaluate.py
```
