"""Evidence-led decision-path metrics derived from the append-only event ledger."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..models import DecisionEvent, Idea, MeetingState


_TERMINAL_STATUSES = {"adopted", "compromise", "rejected", "superseded"}
_SUPPORT_EVENT_TYPES = {"idea_supported"}
_REFINEMENT_EVENT_TYPES = {"idea_refined"}
_DECISION_EVENT_TYPES = {
    "idea_adopted",
    "idea_compromised",
    "idea_status_changed",
}


def _event_order(event: DecisionEvent) -> tuple[Any, ...]:
    suffix = event.id[1:] if event.id.startswith("D") else ""
    numeric_id = int(suffix) if suffix.isdigit() else -1
    return (event.seq, event.timestamp_s, numeric_id, event.recorded_at, event.id)


def _event_payload(event: DecisionEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "event_type": event.event_type,
        "seq": event.seq,
        "timestamp_s": event.timestamp_s,
        "recorded_at": event.recorded_at,
        "source": event.source,
        "actor_speaker_id": event.actor_speaker_id,
        "actor_speaker_name": event.actor_speaker_name,
        "utterance_id": event.utterance_id,
        "conflict_id": event.conflict_id,
        "from_status": event.from_status,
        "to_status": event.to_status,
        "details": dict(event.details),
    }


def _path_for_idea(
    idea: Idea,
    state: MeetingState,
    events: list[DecisionEvent],
    participant_ids: set[str],
) -> dict[str, Any]:
    idea_events = sorted(
        [event for event in events if event.idea_id == idea.id],
        key=_event_order,
    )
    proposal_events = [
        event for event in idea_events if event.event_type == "idea_proposed"
    ]
    proposal_event = proposal_events[0] if proposal_events else None

    support_events = [
        event for event in idea_events
        if event.event_type in _SUPPORT_EVENT_TYPES
    ]
    refinement_events = [
        event for event in idea_events
        if event.event_type in _REFINEMENT_EVENT_TYPES
    ]
    decision_events = [
        event for event in idea_events
        if event.event_type in _DECISION_EVENT_TYPES
    ]

    status_events = [
        event for event in decision_events
        if event.to_status is not None
        or event.event_type in {"idea_adopted", "idea_compromised"}
    ]
    latest_status_event = status_events[-1] if status_events else None
    latest_status = (
        (latest_status_event.to_status or "").lower()
        if latest_status_event is not None
        else None
    )
    outcome = None
    outcome_event = None
    reopened_after_terminal = False
    if latest_status_event is not None:
        if latest_status in _TERMINAL_STATUSES:
            outcome = latest_status
            outcome_event = latest_status_event
        elif latest_status is None:
            outcome = {
                "idea_adopted": "adopted",
                "idea_compromised": "compromise",
            }.get(latest_status_event.event_type)
            if outcome is not None:
                outcome_event = latest_status_event

    terminal_seen = False
    for event in status_events:
        status = (event.to_status or "").lower()
        if status in _TERMINAL_STATUSES:
            terminal_seen = True
        elif terminal_seen and status:
            reopened_after_terminal = True

    related_conflicts = [
        conflict for conflict in state.conflicts
        if idea.id in {conflict.idea_a_id, conflict.idea_b_id}
    ]
    related_conflict_ids = {conflict.id for conflict in related_conflicts}
    conflict_events = sorted(
        [
            event for event in events
            if event.conflict_id in related_conflict_ids
            and event.event_type in {"conflict_detected", "conflict_status_changed"}
        ],
        key=_event_order,
    )

    supporter_ids = sorted({
        event.actor_speaker_id
        for event in support_events
        if event.actor_speaker_id in participant_ids
    })
    refiner_ids = sorted({
        event.actor_speaker_id
        for event in refinement_events
        if event.actor_speaker_id in participant_ids
    })
    engaged_ids = sorted({
        event.actor_speaker_id
        for event in idea_events + conflict_events
        if event.actor_speaker_id in participant_ids
        and event.event_type in (
            {"idea_proposed", "conflict_detected", "conflict_status_changed"}
            | _SUPPORT_EVENT_TYPES
            | _REFINEMENT_EVENT_TYPES
            | _DECISION_EVENT_TYPES
        )
    })

    latency_seconds = None
    turn_latency = None
    if (
        proposal_event is not None
        and outcome_event is not None
        and outcome_event.seq >= proposal_event.seq
        and outcome_event.timestamp_s >= proposal_event.timestamp_s
    ):
        latency_seconds = round(
            outcome_event.timestamp_s - proposal_event.timestamp_s,
            3,
        )
        turn_latency = outcome_event.seq - proposal_event.seq

    participant_count = len(participant_ids)
    event_type_counts = Counter(event.event_type for event in idea_events)
    recorded_status = (
        outcome_event.to_status
        if outcome_event is not None and outcome_event.to_status
        else outcome
    )

    return {
        "idea_id": idea.id,
        "title": idea.title,
        "topic_id": idea.topic_id,
        "originator_id": idea.originator_id,
        "proposal_event_found": proposal_event is not None,
        "proposal_seq": proposal_event.seq if proposal_event else None,
        "proposal_timestamp_s": proposal_event.timestamp_s if proposal_event else None,
        "outcome": outcome,
        "recorded_final_status": recorded_status,
        "outcome_event_id": outcome_event.id if outcome_event else None,
        "outcome_seq": outcome_event.seq if outcome_event else None,
        "reopened_after_terminal": reopened_after_terminal,
        "status_transitions": [
            {
                "event_id": event.id,
                "seq": event.seq,
                "from_status": event.from_status,
                "to_status": event.to_status,
                "event_type": event.event_type,
                "source": event.source,
                "actor_speaker_id": event.actor_speaker_id,
            }
            for event in status_events
        ],
        "decision_latency_seconds": latency_seconds,
        "decision_latency_turns": turn_latency,
        "support_event_count": len(support_events),
        "supporter_ids": supporter_ids,
        "unique_supporter_count": len(supporter_ids),
        "refinement_event_count": len(refinement_events),
        "refiner_ids": refiner_ids,
        "unique_refiner_count": len(refiner_ids),
        "engaged_participant_ids": engaged_ids,
        "engaged_participant_count": len(engaged_ids),
        "participant_count": participant_count,
        "participant_coverage": (
            round(len(engaged_ids) / participant_count, 4)
            if participant_count
            else None
        ),
        "related_conflict_ids": sorted(related_conflict_ids),
        "related_conflict_count": len(related_conflict_ids),
        "conflict_event_count": len(conflict_events),
        "event_count": len(idea_events),
        "event_counts_by_type": dict(sorted(event_type_counts.items())),
        "has_recorded_proposal_event": proposal_event is not None,
        "has_recorded_outcome_event": outcome_event is not None,
        "events": [_event_payload(event) for event in idea_events],
        "conflict_events": [_event_payload(event) for event in conflict_events],
        "history_note": (
            None
            if proposal_event is not None
            else "No idea_proposed event is recorded. Proposal timing is not inferred from the current idea record."
        ),
    }


def build_decision_paths(
    state: MeetingState,
    *,
    through_seq: int | None = None,
) -> dict[str, Any]:
    """Summarize proposal-to-outcome paths using only events in the ledger.

    Current Idea.status is deliberately not used as evidence of a historical
    outcome. Legacy meetings without decision events return incomplete paths.
    """
    if through_seq is not None and through_seq < 0:
        raise ValueError("through_seq must be zero or greater")

    events = [
        event for event in state.decision_events
        if through_seq is None or event.seq <= through_seq
    ]
    events.sort(key=_event_order)
    ideas = [
        idea for idea in state.ideas
        if through_seq is None or idea.first_seq <= through_seq
    ]
    observed_participant_ids = {
        utterance.speaker_id
        for utterance in state.utterances
        if through_seq is None or utterance.seq <= through_seq
    }
    valid_speaker_ids = {speaker.id for speaker in state.speakers}
    observed_participant_ids.update(
        event.actor_speaker_id
        for event in events
        if event.actor_speaker_id in valid_speaker_ids
    )
    conflicts = [
        conflict for conflict in state.conflicts
        if through_seq is None or conflict.seq <= through_seq
    ]
    scoped_state = state.model_copy(
        update={"conflicts": conflicts},
        deep=False,
    )

    paths = [
        _path_for_idea(idea, scoped_state, events, observed_participant_ids)
        for idea in sorted(ideas, key=lambda item: (item.first_seq, item.id))
    ]

    outcome_counts = Counter(
        path["outcome"] or "no_recorded_outcome"
        for path in paths
    )
    proposal_count = sum(path["proposal_event_found"] for path in paths)
    decided_paths = [
        path for path in paths
        if path["decision_latency_seconds"] is not None
    ]
    average_latency = (
        round(
            sum(path["decision_latency_seconds"] for path in decided_paths)
            / len(decided_paths),
            3,
        )
        if decided_paths
        else None
    )
    event_counts = Counter(event.event_type for event in events)

    return {
        "schema_version": "1.0",
        "meeting_id": state.id,
        "through_seq": through_seq,
        "event_history_available": bool(state.decision_events),
        "history_note": (
            None
            if state.decision_events
            else "No decision-event history is available. Outcomes and proposal times are not inferred from current idea statuses."
        ),
        "summary": {
            "idea_count": len(paths),
            "ideas_with_proposal_event": proposal_count,
            "ideas_without_proposal_event": len(paths) - proposal_count,
            "ideas_with_recorded_outcome": sum(
                path["outcome"] is not None for path in paths
            ),
            "outcomes": dict(sorted(outcome_counts.items())),
            "decision_events": len(events),
            "decision_events_by_type": dict(sorted(event_counts.items())),
            "average_decision_latency_seconds": average_latency,
            "participant_count": len(observed_participant_ids),
            "conflict_count_in_scope": len(conflicts),
        },
        "paths": paths,
    }
