# MediSync AI

**Medical Document Parsing & Human-in-the-Loop Verification System**

MediSync AI transforms unstructured medical documents (PDF reports, `.txt` files, or pasted clinical notes) into structured, actionable health items using Groq LLMs, with a **Human-in-the-Loop (HITL)** verification dashboard to review, edit, approve, reject, and export every extracted action.

> **Disclaimer:** MediSync AI is a document-processing and organizational tool. It is **not** a medical diagnosis, triage, or treatment system. Always verify extracted actions against the original document or with a qualified healthcare professional.

## Key Features

- **In-Memory Document Ingestion**: Parse multi-page PDFs (`pypdf`), plain text files (`.txt`), or pasted clinical text with validation and raw text preview.
- **Groq LLM Extraction Engine**: Uses the official `groq` Python SDK with `response_format={"type": "json_object"}` and strict anti-hallucination prompting.
- **Pydantic Schema Validation**: Normalizes and validates categories (`medication`, `appointment`, `lab_test`, `lifestyle`), priorities (`High`, `Medium`, `Low`), and approval statuses (`Pending`, `Approved`, `Rejected`).
- **HITL Verification Dashboard**: Editable `st.data_editor` table with session-state persistence, status filters, bulk approve/reject controls, manual action entry, and row deletion.
- **Verified Exports**: Confirmation-gated **JSON** and **CSV** downloads that export **Approved** actions by default.

## Technology Stack

- Python 3.10+
- Streamlit
- Groq API (`groq` Python SDK)
- `pypdf`
- `pandas`
- `pydantic`
- `python-dotenv`
- `pytest`

## Project Structure

```text
MediSync-AI/
├── app.py                  # Streamlit application and HITL dashboard
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore
├── README.md
├── modules/
│   ├── __init__.py
│   ├── document_parser.py  # In-memory PDF and TXT parsing
│   ├── groq_engine.py      # Groq API integration and JSON validation
│   ├── schemas.py          # Pydantic models and enums
│   ├── export_engine.py    # JSON and CSV exporters
│   └── utils.py            # Shared helpers, deduplication, DataFrame sync
├── samples/
│   └── sample_discharge_summary.txt
└── tests/
    └── test_medisync.py
```

## Setup & Installation

1. **Create and activate a virtual environment** (from `MediSync-AI/`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure Groq API key**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set your key:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```
4. **Run the Streamlit app**:
   ```powershell
   streamlit run app.py
   ```

## Running Tests

```powershell
pytest -v
```

## Example Workflow

1. **Upload Document** — Upload a `.pdf`/`.txt` file or paste clinical text.
2. **Extract Text** — Inspect the parsed raw text in the expandable preview.
3. **Groq AI Processing** — Click **Extract Health Actions with Groq AI**.
4. **Human Verification** — Review, edit, flag, add, approve, or reject actions in the HITL table.
5. **Confirm & Export** — Check the review confirmation box and download verified JSON or CSV files.

## Privacy & Limitations

- Uploaded documents are processed strictly in memory and are not written to a database or committed to disk.
- Scanned image-only PDFs without embedded text require OCR before uploading.
- Live AI extraction requires a valid `GROQ_API_KEY`.
