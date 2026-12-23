"""JSON and CSV export generation for verified health actions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterable, List

from modules.schemas import ApprovalStatus, HealthAction
from modules.utils import actions_to_dataframe, compute_action_counts


def filter_actions_for_export(
    actions: Iterable[HealthAction],
    include_pending: bool = False,
    include_rejected: bool = False,
) -> List[HealthAction]:
    """Filter actions for export. Defaults to approved actions only."""
    allowed = {ApprovalStatus.APPROVED.value}
    if include_pending:
        allowed.add(ApprovalStatus.PENDING.value)
    if include_rejected:
        allowed.add(ApprovalStatus.REJECTED.value)
    return [item for item in actions if str(item.status) in allowed]


def export_actions_to_json(
    actions: Iterable[HealthAction],
    include_pending: bool = False,
    include_rejected: bool = False,
    source_filename: str = "",
) -> str:
    """Serialize filtered health actions to clean, structured JSON."""
    all_actions = list(actions)
    selected = filter_actions_for_export(
        all_actions,
        include_pending=include_pending,
        include_rejected=include_rejected,
    )
    payload = {
        "application": "MediSync AI",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_document": source_filename,
        "summary": compute_action_counts(all_actions),
        "exported_count": len(selected),
        "actions": [item.model_dump() for item in selected],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def export_actions_to_csv(
    actions: Iterable[HealthAction],
    include_pending: bool = False,
    include_rejected: bool = False,
) -> str:
    """Serialize filtered health actions to UTF-8 CSV."""
    selected = filter_actions_for_export(
        actions,
        include_pending=include_pending,
        include_rejected=include_rejected,
    )
    df = actions_to_dataframe(selected)
    return df.to_csv(index=False)
