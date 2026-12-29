"""
Verification script for the Agentic Insurance Policy & Claims Assistant.
Checks:
1. Required dependencies
2. Sample insurance documents & text extraction with metadata
3. Chunking pipeline
4. SQLite database & dummy policy lookup + claim document check
5. Gemini API key & live embedding check (if key is configured)
"""

import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv(override=True)

print("=" * 60)
print(" STARTING AGENTIC INSURANCE ASSISTANT VERIFICATION")
print("=" * 60)

# Step 1: Check dependencies
print("\n[Step 1] Checking installed dependencies...")
modules = [
    "streamlit",
    "langchain",
    "langchain_community",
    "langchain_google_genai",
    "google.genai",
    "pydantic",
    "faiss",
    "pypdf",
    "docx",
    "dotenv",
]
for mod in modules:
    try:
        __import__(mod)
        print(f"  [OK] {mod} is installed.")
    except ImportError as e:
        print(f"  [FAIL] {mod} failed: {e}")
        sys.exit(1)

# Step 2: Check sample insurance documents
sample_doc = os.path.join("sample_docs", "Sample_Motor_Policy_Demo.docx")
print(f"\n[Step 2] Checking sample document: '{sample_doc}'...")
if not os.path.exists(sample_doc):
    print(f"  [FAIL] Sample document '{sample_doc}' not found.")
    sys.exit(1)
print(f"  [OK] Found '{sample_doc}'.")

# Step 3: Test segment extraction & chunking
print("\n[Step 3] Testing DOCX extraction and chunking...")
from indexing import extract_segments_from_file
from langchain_text_splitters import RecursiveCharacterTextSplitter

class _FileObj:
    def __init__(self, path):
        self.name = os.path.basename(path)
        self.size = os.path.getsize(path)
        self._f = open(path, "rb")
    def seek(self, p, whence=0): return self._f.seek(p, whence)
    def tell(self): return self._f.tell()
    def read(self, n=-1): return self._f.read(n)
    def __getattr__(self, name): return getattr(self._f, name)
    def close(self): self._f.close()

fobj = _FileObj(sample_doc)
try:
    segments = extract_segments_from_file(fobj)
finally:
    fobj.close()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.create_documents(
    [s["text"] for s in segments],
    metadatas=[s["metadata"] for s in segments],
)
print(f"  [OK] Extracted {len(segments)} section(s) -> {len(chunks)} chunk(s).")

# Step 4: Test SQLite DB & deterministic tools
print("\n[Step 4] Testing SQLite DB and Python tools...")
from database.database import init_db
from agent.tools import execute_tool

init_db()
pol_res = execute_tool("lookup_policy_details", {"policy_id": "POL-1001"})
assert pol_res.get("found") is True, f"Expected POL-1001 to be found: {pol_res}"
print(f"  [OK] Policy lookup succeeded: {pol_res['policy']['policy_type']}")

doc_res = execute_tool(
    "check_claim_documents",
    {"claim_type": "Motor Accident", "submitted_documents": ["Signed Claim Form"]},
)
assert doc_res.get("is_complete") is False and len(doc_res.get("missing_documents", [])) > 0
print(f"  [OK] Claim doc check detected {len(doc_res['missing_documents'])} missing docs.")

sum_res = execute_tool(
    "generate_claim_summary",
    {
        "policy_id": "POL-1001",
        "claim_type": "Motor Accident",
        "incident_description": "Minor bumper collision at traffic signal.",
        "submitted_documents": ["Signed Claim Form"],
        "missing_documents": doc_res["missing_documents"],
    },
)
assert sum_res.get("requires_human_review") is True
print("  [OK] Claim summary generated and flagged for human review.")

# Step 5: Check API Key & live embedding
print("\n[Step 5] Checking Google Gemini API Key...")
api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
if api_key.startswith("AIzaSy"):
    from indexing import get_embedding_model
    model = get_embedding_model(api_key=api_key)
    emb = model.embed_query("Hello world")
    print(f"  [OK] Live embedding successful! Dimension: {len(emb)}")
else:
    print("  [INFO] GEMINI_API_KEY not set or non-standard format; skipping live API check.")

print("\n" + "=" * 60)
print(" VERIFICATION COMPLETED SUCCESSFULLY")
print("=" * 60)
