"""Automated tests for MediSync AI core modules."""

from __future__ import annotations

import json
import pytest

from modules.document_parser import (
    DocumentParseError,
    parse_pdf_bytes,
    parse_raw_text,
    parse_text_bytes,
    parse_uploaded_file,
)
from modules.export_engine import (
    export_actions_to_csv,
    export_actions_to_json,
    filter_actions_for_export,
)
from modules.groq_engine import (
    GroqExtractionError,
    extract_health_actions,
    parse_llm_json_response,
)
from modules.schemas import ActionCategory, ApprovalStatus, HealthAction, PriorityLevel
from modules.utils import (
    actions_to_dataframe,
    compute_action_counts,
    dataframe_to_actions,
    deduplicate_actions,
)


def test_parse_raw_text_valid_and_empty():
    doc = parse_raw_text("Take Amoxicillin 500 mg twice daily.")
    assert doc.word_count == 6
    assert doc.page_count == 1
    assert doc.file_type == "text_input"

    with pytest.raises(DocumentParseError):
        parse_raw_text("   ")


def test_parse_text_bytes_and_unsupported():
    doc = parse_text_bytes(b"Follow up in 2 weeks.", filename="notes.txt")
    assert doc.text == "Follow up in 2 weeks."

    with pytest.raises(DocumentParseError):
        parse_text_bytes(b"", filename="empty.txt")

    with pytest.raises(DocumentParseError):
        parse_uploaded_file(b"data", filename="report.docx")


def test_parse_corrupted_pdf():
    with pytest.raises(DocumentParseError):
        parse_pdf_bytes(b"not a real pdf", filename="bad.pdf")


def test_schema_normalization():
    action = HealthAction(
        category="prescription",
        action="Take Lisinopril 10 mg daily",
        priority="urgent",
        status="pending_review",
    )
    assert action.category == ActionCategory.MEDICATION.value
    assert action.priority == PriorityLevel.HIGH.value
    assert action.status == ApprovalStatus.PENDING.value


def test_parse_llm_json_response_and_deduplication():
    raw = json.dumps(
        {
            "actions": [
                {
                    "category": "medication",
                    "action": "Continue Metformin 500 mg twice daily",
                    "details": "With meals",
                    "date": "",
                    "priority": "High",
                    "source_text": "Continue Metformin 500 mg PO twice daily with meals.",
                    "status": "Pending",
                },
                {
                    "category": "medication",
                    "action": "Continue Metformin 500 mg twice daily",
                    "details": "Duplicate entry",
                    "date": "",
                    "priority": "High",
                    "source_text": "Continue Metformin 500 mg PO twice daily with meals.",
                    "status": "Pending",
                },
            ],
            "document_notes": "Hypertension documented as history.",
        }
    )
    result = parse_llm_json_response(raw, model_used="mock-model")
    assert len(result.actions) == 1
    assert any("duplicate" in w.lower() for w in result.warnings)
    assert result.document_notes == "Hypertension documented as history."


def test_parse_llm_json_malformed():
    with pytest.raises(GroqExtractionError):
        parse_llm_json_response("{invalid json")


def test_extract_missing_api_key():
    with pytest.raises(GroqExtractionError):
        extract_health_actions("Sample medical text.", api_key="")


def test_dataframe_roundtrip_and_counts():
    items = [
        HealthAction(category="medication", action="Take A", status="Approved"),
        HealthAction(category="lab_test", action="Order HbA1c", status="Pending", needs_review=True),
        HealthAction(category="lifestyle", action="Walk daily", status="Rejected"),
    ]
    df = actions_to_dataframe(items)
    restored, errors = dataframe_to_actions(df)
    assert not errors
    assert len(restored) == 3

    counts = compute_action_counts(restored)
    assert counts["total"] == 3
    assert counts["approved"] == 1
    assert counts["pending"] == 1
    assert counts["rejected"] == 1
    assert counts["needs_review"] == 1


def test_export_defaults_to_approved_only():
    items = [
        HealthAction(category="medication", action="Approved Med", status="Approved"),
        HealthAction(category="appointment", action="Pending Visit", status="Pending"),
        HealthAction(category="lifestyle", action="Rejected Note", status="Rejected"),
    ]

    approved_only = filter_actions_for_export(items)
    assert len(approved_only) == 1
    assert approved_only[0].action == "Approved Med"

    json_str = export_actions_to_json(items, source_filename="sample.txt")
    parsed = json.loads(json_str)
    assert parsed["exported_count"] == 1
    assert parsed["actions"][0]["action"] == "Approved Med"

    csv_str = export_actions_to_csv(items)
    assert "Approved Med" in csv_str
    assert "Pending Visit" not in csv_str
    assert "Rejected Note" not in csv_str
