"""Append-only decision event recording and timeline projection."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..models import DecisionEvent, MeetingState


def record_decision_event(
    state: MeetingState,
    event_type: str,
    *,
    seq: int | None = None,
    actor_speaker_id: str | None = None,
    idea_id: str | None = None,
    conflict_id: str | None = None,
    utterance_id: str | None = None,
    from_status: str | None = None,
    to_status: str | None = None,
    source: str = "analyzer",
    details: dict[str, Any] | None = None,
) -> DecisionEvent:
    """Append one event without rewriting earlier records.

    Analyzer events point to the utterance that produced them and use that
    utterance's start time. Manual status changes use the end of the latest
    recorded turn as temporal context, but deliberately have no utterance link.
    """
    if seq is None:
        seq = state.utterances[-1].seq if state.utterances else 0

    utterance = next((item for item in state.utterances if item.seq == seq), None)
    if source == "analyzer":
        if utterance_id is None and utterance is not None:
            utterance_id = utterance.id
        timestamp_s = utterance.timestamp_s if utterance is not None else 0.0
    else:
        # A manual edit happens after the most recent transcript turn, not during it.
        utterance_id = None
        timestamp_s = (
            utterance.timestamp_s + utterance.duration_s
            if utterance is not None
            else 0.0
        )

    actor = next(
        (speaker for speaker in state.speakers if speaker.id == actor_speaker_id),
        None,
    )
    next_number = max(
        (
            int(event.id[1:])
            for event in state.decision_events
            if event.id.startswith("D") and event.id[1:].isdigit()
        ),
        default=0,
    ) + 1

    event = DecisionEvent(
        id=f"D{next_number}",
        seq=seq,
        timestamp_s=round(timestamp_s, 3),
        recorded_at=datetime.now(timezone.utc).isoformat(),
        event_type=event_type,
        actor_speaker_id=actor_speaker_id,
        actor_speaker_name=actor.name if actor else None,
        idea_id=idea_id,
        conflict_id=conflict_id,
        utterance_id=utterance_id,
        from_status=from_status,
        to_status=to_status,
        source=source,
        details=details or {},
    )
    state.decision_events.append(event)
    return event


def build_decision_timeline(
    state: MeetingState,
    *,
    through_seq: int | None = None,
    event_type: str | None = None,
) -> dict[str, Any]:
    """Return an ordered, filterable view of explicitly recorded events.

    The event log is introduced prospectively. This function never fabricates
    events from the current status of legacy meeting records.
    """
    if through_seq is not None and through_seq < 0:
        raise ValueError("through_seq must be zero or greater")

    events = [
        event.model_dump()
        for event in state.decision_events
        if (through_seq is None or event.seq <= through_seq)
        and (event_type is None or event.event_type == event_type)
    ]
    events.sort(
        key=lambda item: (
            item["seq"],
            item["timestamp_s"],
            int(item["id"][1:])
            if item["id"].startswith("D") and item["id"][1:].isdigit()
            else 0,
        )
    )

    counts: dict[str, int] = {}
    for event in events:
        kind = event["event_type"]
        counts[kind] = counts.get(kind, 0) + 1

    return {
        "schema_version": "1.0",
        "meeting_id": state.id,
        "through_seq": through_seq,
        "event_type": event_type,
        "events": events,
        "counts": {
            "events": len(events),
            "by_event_type": dict(sorted(counts.items())),
        },
        "history_available": bool(state.decision_events),
        "history_note": (
            None
            if state.decision_events
            else (
                "No decision events have been recorded for this meeting. "
                "Events are not reconstructed from current statuses."
            )
        ),
    }
