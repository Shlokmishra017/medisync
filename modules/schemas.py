"""Pydantic data models and validation for MediSync AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ActionCategory(str, Enum):
    """Allowed health action categories."""

    MEDICATION = "medication"
    APPOINTMENT = "appointment"
    LAB_TEST = "lab_test"
    LIFESTYLE = "lifestyle"


class PriorityLevel(str, Enum):
    """Allowed priority levels."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class ApprovalStatus(str, Enum):
    """Human-in-the-loop verification status."""

    PENDING = "Pending"
    APPROVED = "Approved"
    REJECTED = "Rejected"


def _normalize_enum_value(value: object, mapping: dict[str, str], default: str) -> str:
    if isinstance(value, Enum):
        value = value.value
    if value is None:
        return default
    cleaned = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return mapping.get(cleaned, default)


class HealthAction(BaseModel):
    """Represents a single structured health action extracted from a document."""

    model_config = ConfigDict(use_enum_values=True, str_strip_whitespace=True)

    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    category: ActionCategory = Field(
        default=ActionCategory.LIFESTYLE,
        description="Category of action: medication, appointment, lab_test, or lifestyle.",
    )
    action: str = Field(
        ...,
        min_length=1,
        description="Clear, concise description of the required health action.",
    )
    details: str = Field(
        default="",
        description="Additional relevant information such as dosage, frequency, or instructions.",
    )
    date: str = Field(
        default="",
        description="Relevant date or timeframe explicitly mentioned in the document.",
    )
    priority: PriorityLevel = Field(
        default=PriorityLevel.MEDIUM,
        description="Priority level: High, Medium, or Low.",
    )
    source_text: str = Field(
        default="",
        description="Original supporting excerpt from the medical document.",
    )
    status: ApprovalStatus = Field(
        default=ApprovalStatus.PENDING,
        description="Human verification status: Pending, Approved, or Rejected.",
    )
    needs_review: bool = Field(
        default=False,
        description="True if the extraction is uncertain, incomplete, or ambiguous.",
    )
    review_note: str = Field(
        default="",
        description="Optional note flagging why human review is needed.",
    )

    @field_validator("category", mode="before")
    @classmethod
    def validate_category(cls, v: object) -> str:
        mapping = {
            "medication": ActionCategory.MEDICATION.value,
            "medications": ActionCategory.MEDICATION.value,
            "med": ActionCategory.MEDICATION.value,
            "rx": ActionCategory.MEDICATION.value,
            "prescription": ActionCategory.MEDICATION.value,
            "drug": ActionCategory.MEDICATION.value,
            "appointment": ActionCategory.APPOINTMENT.value,
            "appointments": ActionCategory.APPOINTMENT.value,
            "follow_up": ActionCategory.APPOINTMENT.value,
            "followup": ActionCategory.APPOINTMENT.value,
            "visit": ActionCategory.APPOINTMENT.value,
            "referral": ActionCategory.APPOINTMENT.value,
            "lab_test": ActionCategory.LAB_TEST.value,
            "lab": ActionCategory.LAB_TEST.value,
            "labs": ActionCategory.LAB_TEST.value,
            "test": ActionCategory.LAB_TEST.value,
            "imaging": ActionCategory.LAB_TEST.value,
            "blood_work": ActionCategory.LAB_TEST.value,
            "diagnostic": ActionCategory.LAB_TEST.value,
            "lifestyle": ActionCategory.LIFESTYLE.value,
            "diet": ActionCategory.LIFESTYLE.value,
            "exercise": ActionCategory.LIFESTYLE.value,
            "monitoring": ActionCategory.LIFESTYLE.value,
            "self_care": ActionCategory.LIFESTYLE.value,
        }
        return _normalize_enum_value(v, mapping, ActionCategory.LIFESTYLE.value)

    @field_validator("priority", mode="before")
    @classmethod
    def validate_priority(cls, v: object) -> str:
        mapping = {
            "high": PriorityLevel.HIGH.value,
            "urgent": PriorityLevel.HIGH.value,
            "critical": PriorityLevel.HIGH.value,
            "stat": PriorityLevel.HIGH.value,
            "medium": PriorityLevel.MEDIUM.value,
            "med": PriorityLevel.MEDIUM.value,
            "moderate": PriorityLevel.MEDIUM.value,
            "normal": PriorityLevel.MEDIUM.value,
            "low": PriorityLevel.LOW.value,
            "routine": PriorityLevel.LOW.value,
        }
        return _normalize_enum_value(v, mapping, PriorityLevel.MEDIUM.value)

    @field_validator("status", mode="before")
    @classmethod
    def validate_status(cls, v: object) -> str:
        mapping = {
            "pending": ApprovalStatus.PENDING.value,
            "pending_review": ApprovalStatus.PENDING.value,
            "approved": ApprovalStatus.APPROVED.value,
            "rejected": ApprovalStatus.REJECTED.value,
            "declined": ApprovalStatus.REJECTED.value,
        }
        return _normalize_enum_value(v, mapping, ApprovalStatus.PENDING.value)

    @field_validator("details", "date", "source_text", "review_note", mode="before")
    @classmethod
    def coerce_none_to_empty(cls, v: object) -> str:
        if v is None:
            return ""
        return str(v).strip()


class ExtractionResult(BaseModel):
    """Structured payload returned by the LLM extraction engine."""

    actions: List[HealthAction] = Field(default_factory=list)
    document_notes: Optional[str] = Field(
        default="",
        description="Non-actionable observations such as diagnoses or ambiguity warnings.",
    )
    warnings: List[str] = Field(default_factory=list)
    model_used: str = Field(default="")
    extracted_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
