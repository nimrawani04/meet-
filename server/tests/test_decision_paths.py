"""Tests for evidence-led proposal-to-outcome decision paths."""

from app.analyzer.decision_paths import build_decision_paths
from app.demo_data import build_demo_meeting
from app.models import DecisionEvent


def _event(
    event_id,
    event_type,
    seq,
    *,
    idea_id=None,
    conflict_id=None,
    actor_speaker_id=None,
    utterance_id=None,
    timestamp_s=0.0,
    source="analyzer",
    from_status=None,
    to_status=None,
):
    return DecisionEvent(
        id=event_id,
        event_type=event_type,
        seq=seq,
        timestamp_s=timestamp_s,
        recorded_at="2026-12-30T05:00:00+00:00",
        idea_id=idea_id,
        conflict_id=conflict_id,
        actor_speaker_id=actor_speaker_id,
        actor_speaker_name=None,
        utterance_id=utterance_id,
        source=source,
        from_status=from_status,
        to_status=to_status,
    )


def _path_fixture():
    state = build_demo_meeting()
    state.decision_events = []
    idea = state.ideas[0]
    turns_by_seq = {turn.seq: turn for turn in state.utterances}
    origin_turn = turns_by_seq[idea.first_seq]
    support_turn = turns_by_seq[idea.first_seq + 1]
    refine_turn = turns_by_seq[idea.first_seq + 2]
    finish_turn = turns_by_seq[idea.first_seq + 3]

    supporter = next(
        speaker for speaker in state.speakers
        if speaker.id == support_turn.speaker_id
    )
    refiner = next(
        speaker for speaker in state.speakers
        if speaker.id == refine_turn.speaker_id
    )

    conflict = state.conflicts[0]
    conflict.idea_a_id = idea.id
    for other_conflict in state.conflicts[1:]:
        other_conflict.idea_a_id = None
        other_conflict.idea_b_id = None
    conflict_turn = turns_by_seq[conflict.seq]

    state.decision_events = [
        _event(
            "D1", "idea_proposed", origin_turn.seq,
            idea_id=idea.id, actor_speaker_id=idea.originator_id,
            utterance_id=origin_turn.id, timestamp_s=origin_turn.timestamp_s,
        ),
        _event(
            "D2", "idea_supported", support_turn.seq,
            idea_id=idea.id, actor_speaker_id=supporter.id,
            utterance_id=support_turn.id, timestamp_s=support_turn.timestamp_s,
        ),
        _event(
            "D3", "idea_refined", refine_turn.seq,
            idea_id=idea.id, actor_speaker_id=refiner.id,
            utterance_id=refine_turn.id, timestamp_s=refine_turn.timestamp_s,
        ),
        _event(
            "D4", "conflict_detected", conflict_turn.seq,
            conflict_id=conflict.id,
            actor_speaker_id=conflict_turn.speaker_id,
            utterance_id=conflict_turn.id,
            timestamp_s=conflict_turn.timestamp_s,
        ),
        _event(
            "D5", "idea_status_changed", finish_turn.seq,
            idea_id=idea.id, source="manual",
            from_status="building", to_status="adopted",
            timestamp_s=finish_turn.timestamp_s + finish_turn.duration_s,
        ),
    ]
    return state, idea, supporter, refiner, conflict, finish_turn


def test_decision_path_reports_event_backed_lifecycle_and_latency():
    state, idea, supporter, refiner, conflict, finish_turn = _path_fixture()

    report = build_decision_paths(state)
    path = next(item for item in report["paths"] if item["idea_id"] == idea.id)

    proposal = state.decision_events[0]
    assert path["proposal_event_found"] is True
    assert path["outcome"] == "adopted"
    assert path["outcome_event_id"] == "D5"
    assert path["decision_latency_seconds"] == round(
        finish_turn.timestamp_s + finish_turn.duration_s - proposal.timestamp_s,
        3,
    )
    assert path["decision_latency_turns"] == finish_turn.seq - proposal.seq
    assert path["supporter_ids"] == [supporter.id]
    assert path["refiner_ids"] == [refiner.id]
    assert path["related_conflict_ids"] == [conflict.id]
    assert path["conflict_event_count"] == 1
    assert path["has_recorded_proposal_event"] is True
    assert path["has_recorded_outcome_event"] is True

    assert report["summary"]["ideas_with_proposal_event"] >= 1
    assert report["summary"]["ideas_with_recorded_outcome"] >= 1
    assert report["summary"]["average_decision_latency_seconds"] is not None


def test_later_status_reversal_supersedes_earlier_adoption():
    state, idea, _, _, _, _ = _path_fixture()
    latest_turn = max(state.utterances, key=lambda turn: turn.seq)
    state.decision_events.append(
        _event(
            "D6",
            "idea_status_changed",
            latest_turn.seq,
            idea_id=idea.id,
            source="manual",
            from_status="adopted",
            to_status="building",
            timestamp_s=latest_turn.timestamp_s + latest_turn.duration_s,
        )
    )

    report = build_decision_paths(state)
    path = next(item for item in report["paths"] if item["idea_id"] == idea.id)

    assert path["outcome"] is None
    assert path["outcome_event_id"] is None
    assert path["has_recorded_outcome_event"] is False
    assert path["reopened_after_terminal"] is True
    assert [item["to_status"] for item in path["status_transitions"]] == [
        "adopted",
        "building",
    ]


def test_legacy_current_status_is_not_invented_as_historical_outcome():
    state = build_demo_meeting()
    state.decision_events = []
    state.ideas[0].status = "adopted"

    report = build_decision_paths(state)
    path = next(
        item for item in report["paths"]
        if item["idea_id"] == state.ideas[0].id
    )

    assert report["event_history_available"] is False
    assert "not inferred" in report["history_note"]
    assert path["proposal_event_found"] is False
    assert path["outcome"] is None
    assert path["decision_latency_seconds"] is None
    assert report["summary"]["outcomes"]["no_recorded_outcome"] >= 1


def test_historical_prefix_excludes_future_events_and_participants():
    state, idea, _, _, _, _ = _path_fixture()
    prefix = idea.first_seq + 1
    expected_participants = {
        turn.speaker_id
        for turn in state.utterances
        if turn.seq <= prefix
    }

    report = build_decision_paths(state, through_seq=prefix)
    path = next(item for item in report["paths"] if item["idea_id"] == idea.id)

    assert report["through_seq"] == prefix
    assert report["summary"]["participant_count"] == len(expected_participants)
    assert all(event["seq"] <= prefix for event in path["events"])
    assert path["outcome"] is None
    assert path["decision_latency_seconds"] is None


def test_negative_sequence_is_rejected():
    state = build_demo_meeting()
    try:
        build_decision_paths(state, through_seq=-1)
    except ValueError as exc:
        assert "zero or greater" in str(exc)
    else:
        raise AssertionError("Negative through_seq should be rejected")
