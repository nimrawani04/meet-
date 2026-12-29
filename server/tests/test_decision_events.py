"""Tests for the append-only decision provenance ledger and timeline."""

from app.analyzer.decision_events import build_decision_timeline, record_decision_event
from app.analyzer.rules import analyze_and_append_turn
from app.models import MeetingState, Speaker


def make_state():
    state = MeetingState(
        id="decision-test",
        title="Decision provenance",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    first = Speaker(
        id="S1", name="Asha", color="#2563EB", initials="A"
    )
    second = Speaker(
        id="S2", name="Bilal", color="#E11D48", initials="B"
    )
    state.speakers.extend([first, second])
    return state, first, second


def test_old_meeting_payload_defaults_to_empty_event_ledger():
    state = MeetingState.model_validate(
        {
            "id": "legacy",
            "title": "Legacy meeting",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "utterances": [],
        }
    )

    assert state.decision_events == []
    timeline = build_decision_timeline(state)
    assert timeline["history_available"] is False
    assert timeline["events"] == []
    assert "not reconstructed" in timeline["history_note"]


def test_record_event_captures_transcript_and_recording_timestamps():
    state, speaker, _ = make_state()
    analyze_and_append_turn(
        state,
        speaker,
        "We should add a backup server for reliability.",
        duration_s=3.0,
    )

    event = state.decision_events[0]
    assert event.event_type == "idea_proposed"
    assert event.seq == 1
    assert event.timestamp_s == state.utterances[0].timestamp_s
    assert event.utterance_id == state.utterances[0].id
    assert event.actor_speaker_id == speaker.id
    assert event.source == "analyzer"
    assert event.recorded_at


def test_analyzer_records_support_adoption_and_conflict_events():
    state, first, second = make_state()
    analyze_and_append_turn(
        state, first, "We should add a backup server for reliability."
    )
    analyze_and_append_turn(
        state, second, "I agree, let's adopt the backup server."
    )
    analyze_and_append_turn(
        state, first, "I disagree, the backup server is too expensive and risky."
    )

    event_types = [event.event_type for event in state.decision_events]
    assert "idea_proposed" in event_types
    assert "idea_supported" in event_types
    assert "idea_adopted" in event_types
    assert "conflict_detected" in event_types

    for event in state.decision_events:
        assert event.seq >= 1
        assert event.utterance_id in {turn.id for turn in state.utterances}
        assert event.source == "analyzer"


def test_timeline_filters_by_sequence_and_type_and_counts_events():
    state, speaker, _ = make_state()
    analyze_and_append_turn(
        state, speaker, "We should add a backup server for reliability."
    )
    record_decision_event(
        state,
        "idea_status_changed",
        seq=1,
        idea_id=state.ideas[0].id,
        from_status="proposed",
        to_status="rejected",
        source="manual",
        details={"reason": "Test decision"},
    )

    full = build_decision_timeline(state)
    assert full["counts"]["events"] == 2
    assert full["counts"]["by_event_type"] == {
        "idea_proposed": 1,
        "idea_status_changed": 1,
    }

    through_first_turn = build_decision_timeline(state, through_seq=1)
    assert len(through_first_turn["events"]) == 2

    proposed_only = build_decision_timeline(state, event_type="idea_proposed")
    assert len(proposed_only["events"]) == 1
    assert proposed_only["events"][0]["event_type"] == "idea_proposed"


def test_same_turn_events_keep_numeric_insertion_order():
    state, _, _ = make_state()
    for index in range(12):
        record_decision_event(
            state,
            "idea_status_changed",
            seq=0,
            from_status=f"status-{index}",
            to_status=f"status-{index + 1}",
            source="manual",
        )

    timeline = build_decision_timeline(state)
    assert [event["id"] for event in timeline["events"]] == [
        f"D{index}" for index in range(1, 13)
    ]


def test_timeline_rejects_negative_sequence():
    state, _, _ = make_state()
    try:
        build_decision_timeline(state, through_seq=-1)
    except ValueError as exc:
        assert "zero or greater" in str(exc)
    else:
        raise AssertionError("Negative sequence should be rejected")


def test_manual_event_is_distinguished_from_analyzer_event():
    state, speaker, _ = make_state()
    analyze_and_append_turn(
        state, speaker, "We should add a backup server for reliability."
    )
    event = record_decision_event(
        state,
        "idea_status_changed",
        seq=1,
        idea_id=state.ideas[0].id,
        from_status="proposed",
        to_status="adopted",
        source="manual",
    )

    assert event.source == "manual"
    assert event.from_status == "proposed"
    assert event.to_status == "adopted"
    assert event.utterance_id == state.utterances[0].id
