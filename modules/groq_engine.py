"""Groq LLM integration for structured medical health-action extraction."""

from __future__ import annotations

import json
from typing import Any, List, Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)
from pydantic import ValidationError

from modules.schemas import ExtractionResult, HealthAction
from modules.utils import deduplicate_actions, get_groq_api_key, get_groq_model

MAX_INPUT_CHARS = 24000

SYSTEM_PROMPT = """You are a clinical document-extraction assistant for MediSync AI.
Your job is to extract ONLY explicitly stated, actionable health instructions from the provided medical document text.

STRICT RULES:
1. Extract ONLY instructions explicitly present in the document.
2. NEVER invent medications, dosages, frequencies, dates, lab orders, or medical instructions.
3. Do NOT interpret ambiguous or uncertain medical statements as confirmed instructions.
4. Preserve original medication names, dosages, units, and routes verbatim.
5. Flag uncertain, incomplete, or ambiguous extractions with "needs_review": true and explain why in "review_note".
6. Do NOT generate new medical advice or recommend treatments.
7. Distinguish clearly between a documented diagnosis/history and an actual action item. Do NOT turn a passive diagnosis into an action unless the document explicitly instructs an action.
8. Every extracted action must include "source_text" quoting the exact supporting sentence or phrase from the document.
9. Set "status" to "Pending" for every extracted action.

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this exact structure:
{
  "actions": [
    {
      "category": "medication | appointment | lab_test | lifestyle",
      "action": "Clear description of the required action",
      "details": "Dosage, frequency, preparation, or additional context (empty string if none)",
      "date": "Explicit date or timeframe mentioned (empty string if none)",
      "priority": "High | Medium | Low",
      "source_text": "Exact supporting quote from the document",
      "status": "Pending",
      "needs_review": false,
      "review_note": ""
    }
  ],
  "document_notes": "Brief non-actionable context such as diagnoses mentioned or general warnings (no invented advice)."
}
If no actionable instructions are found, return {"actions": [], "document_notes": "No explicit actionable instructions found in the document."}."""


class GroqExtractionError(Exception):
    """Raised when Groq extraction fails with a user-safe message."""


def _chunk_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> List[str]:
    """Split long documents into paragraph-aware chunks."""
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for paragraph in text.split("\n\n"):
        para_len = len(paragraph) + 2
        if current and current_len + para_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [paragraph]
            current_len = para_len
        elif para_len > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            for start in range(0, len(paragraph), max_chars):
                chunks.append(paragraph[start : start + max_chars])
        else:
            current.append(paragraph)
            current_len += para_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def parse_llm_json_response(
    raw_content: str, model_used: str = ""
) -> ExtractionResult:
    """Parse and validate a raw JSON string from the LLM into ExtractionResult."""
    if not raw_content or not raw_content.strip():
        raise GroqExtractionError("The model returned an empty response.")

    try:
        payload: Any = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise GroqExtractionError(
            "The model returned malformed JSON that could not be parsed."
        ) from exc

    if not isinstance(payload, dict):
        raise GroqExtractionError("Expected a JSON object from the model response.")

    raw_actions = payload.get("actions", [])
    if not isinstance(raw_actions, list):
        raise GroqExtractionError(
            "The model response did not contain a valid 'actions' list."
        )

    validated_actions: List[HealthAction] = []
    warnings: List[str] = []

    for idx, item in enumerate(raw_actions, start=1):
        if not isinstance(item, dict):
            warnings.append(f"Skipped non-object action entry at position {idx}.")
            continue
        try:
            validated_actions.append(HealthAction(**item))
        except ValidationError as exc:
            first_err = exc.errors()[0].get("msg", "validation error")
            warnings.append(f"Skipped invalid action entry #{idx}: {first_err}")

    unique_actions, removed_count = deduplicate_actions(validated_actions)
    if removed_count > 0:
        warnings.append(
            f"Removed {removed_count} duplicate extracted action(s)."
        )

    document_notes = str(payload.get("document_notes") or "").strip()

    return ExtractionResult(
        actions=unique_actions,
        document_notes=document_notes,
        warnings=warnings,
        model_used=model_used,
    )


def extract_health_actions(
    document_text: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> ExtractionResult:
    """Send medical document text to Groq and return validated ExtractionResult."""
    cleaned_text = (document_text or "").strip()
    if not cleaned_text:
        raise GroqExtractionError("Cannot extract actions from empty document text.")

    resolved_key = (api_key if api_key is not None else get_groq_api_key()).strip()
    if not resolved_key or resolved_key == "your_groq_api_key_here":
        raise GroqExtractionError(
            "GROQ_API_KEY is not configured. Add it to your .env file to run live extraction."
        )

    resolved_model = (model or get_groq_model()).strip()

    try:
        client = Groq(api_key=resolved_key)
    except Exception as exc:
        raise GroqExtractionError(
            "Failed to initialize the Groq API client."
        ) from exc

    chunks = _chunk_text(cleaned_text)
    all_actions: List[HealthAction] = []
    all_notes: List[str] = []
    all_warnings: List[str] = []

    if len(chunks) > 1:
        all_warnings.append(
            f"Document was split into {len(chunks)} chunks to stay within token limits."
        )

    for chunk_idx, chunk in enumerate(chunks, start=1):
        user_prompt = (
            f"Extract all explicitly stated, actionable health instructions from the "
            f"following medical document text (part {chunk_idx} of {len(chunks)}):\n\n"
            f"{chunk}"
        )

        try:
            completion = client.chat.completions.create(
                model=resolved_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except AuthenticationError as exc:
            raise GroqExtractionError(
                "Invalid Groq API key. Please verify GROQ_API_KEY in your .env file."
            ) from exc
        except RateLimitError as exc:
            raise GroqExtractionError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except APIConnectionError as exc:
            raise GroqExtractionError(
                "Unable to connect to the Groq API. Check your internet connection."
            ) from exc
        except APIStatusError as exc:
            raise GroqExtractionError(
                f"Groq API returned an error (HTTP {exc.status_code}). Please try again."
            ) from exc
        except Exception as exc:
            raise GroqExtractionError(
                "An unexpected error occurred while contacting the Groq API."
            ) from exc

        choices = getattr(completion, "choices", None)
        if not choices or not getattr(choices[0].message, "content", None):
            all_warnings.append(
                f"Chunk {chunk_idx} returned an empty response from the model."
            )
            continue

        chunk_result = parse_llm_json_response(
            choices[0].message.content,
            model_used=resolved_model,
        )
        all_actions.extend(chunk_result.actions)
        if chunk_result.document_notes:
            all_notes.append(chunk_result.document_notes)
        all_warnings.extend(chunk_result.warnings)

    unique_actions, removed_count = deduplicate_actions(all_actions)
    if removed_count > 0:
        all_warnings.append(
            f"Removed {removed_count} duplicate action(s) across document chunks."
        )

    return ExtractionResult(
        actions=unique_actions,
        document_notes="\n".join(all_notes).strip(),
        warnings=all_warnings,
        model_used=resolved_model,
    )
