"""Shared helper utilities for MediSync AI."""

from __future__ import annotations

import os
import re
from typing import Iterable, List, Tuple

import pandas as pd
from dotenv import load_dotenv

from modules.schemas import ApprovalStatus, HealthAction

load_dotenv()

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

ACTION_COLUMNS = [
    "id",
    "category",
    "action",
    "details",
    "date",
    "priority",
    "source_text",
    "status",
    "needs_review",
    "review_note",
]

CATEGORY_LABELS = {
    "medication": "Medication",
    "appointment": "Appointment",
    "lab_test": "Lab Test",
    "lifestyle": "Lifestyle",
}

CATEGORY_COLORS = {
    "medication": "#0F766E",
    "appointment": "#1D4ED8",
    "lab_test": "#7C3AED",
    "lifestyle": "#059669",
}

STATUS_COLORS = {
    "Pending": "#B45309",
    "Approved": "#047857",
    "Rejected": "#B91C1C",
}


def get_groq_api_key() -> str:
    """Read the Groq API key from the environment."""
    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_model() -> str:
    """Read the configured Groq model name from the environment."""
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is present."""
    key = get_groq_api_key()
    return bool(key) and key != "your_groq_api_key_here"


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for duplicate detection."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def deduplicate_actions(actions: List[HealthAction]) -> Tuple[List[HealthAction], int]:
    """Remove duplicate actions based on normalized (category, action, date)."""
    seen: set[tuple[str, str, str]] = set()
    unique: List[HealthAction] = []
    removed = 0

    for item in actions:
        key = (
            normalize_text(str(item.category)),
            normalize_text(item.action),
            normalize_text(item.date),
        )
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(item)

    return unique, removed


def actions_to_dataframe(actions: Iterable[HealthAction]) -> pd.DataFrame:
    """Convert a list of HealthAction objects into a pandas DataFrame."""
    rows = [item.model_dump() for item in actions]
    if not rows:
        return pd.DataFrame(columns=ACTION_COLUMNS)
    df = pd.DataFrame(rows)
    for col in ACTION_COLUMNS:
        if col not in df.columns:
            df[col] = False if col == "needs_review" else ""
    return df[ACTION_COLUMNS]


def dataframe_to_actions(df: pd.DataFrame) -> Tuple[List[HealthAction], List[str]]:
    """Convert an edited DataFrame back into validated HealthAction objects."""
    actions: List[HealthAction] = []
    errors: List[str] = []

    if df is None or df.empty:
        return actions, errors

    for idx, row in df.iterrows():
        raw_action = str(row.get("action", "") or "").strip()
        if not raw_action:
            continue

        payload = {
            "id": str(row.get("id", "") or "").strip() or None,
            "category": row.get("category", "lifestyle"),
            "action": raw_action,
            "details": "" if pd.isna(row.get("details")) else str(row.get("details", "")),
            "date": "" if pd.isna(row.get("date")) else str(row.get("date", "")),
            "priority": row.get("priority", "Medium"),
            "source_text": (
                "" if pd.isna(row.get("source_text")) else str(row.get("source_text", ""))
            ),
            "status": row.get("status", ApprovalStatus.PENDING.value),
            "needs_review": bool(row.get("needs_review", False))
            if not pd.isna(row.get("needs_review", False))
            else False,
            "review_note": (
                "" if pd.isna(row.get("review_note")) else str(row.get("review_note", ""))
            ),
        }
        if payload["id"] is None:
            del payload["id"]

        try:
            actions.append(HealthAction(**payload))
        except Exception as exc:
            errors.append(f"Row {idx + 1}: {exc}")

    return actions, errors


def compute_action_counts(actions: Iterable[HealthAction]) -> dict[str, int]:
    """Compute summary counts by approval status and review flags."""
    counts = {
        "total": 0,
        "pending": 0,
        "approved": 0,
        "rejected": 0,
        "needs_review": 0,
    }
    for item in actions:
        counts["total"] += 1
        status = str(item.status)
        if status == ApprovalStatus.APPROVED.value:
            counts["approved"] += 1
        elif status == ApprovalStatus.REJECTED.value:
            counts["rejected"] += 1
        else:
            counts["pending"] += 1
        if item.needs_review:
            counts["needs_review"] += 1
    return counts
