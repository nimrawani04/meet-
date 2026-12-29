"""Tests for cautious, provenance-aware deliberation review cues."""

from app.analyzer.decision_review import analyze_decision_reviews
from app.models import Conflict, Idea, MeetingState, Speaker, Utterance


def _state():
    state = MeetingState(
        id="review-test",
        title="Decision review",
        created_at="2026-12-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
    )
    for idx, name in enumerate(("Alice", "Bob", "Cara", "Dev"), start=1):
        state.speakers.append(
            Speaker(id=f"S{idx}", name=name, role="Participant",
                    color="#123456", initials=name[:2].upper(), first_seq=idx)
        )
    state.topics.append(
        __import__("app.models", fromlist=["TopicSegment"]).TopicSegment(
            id="T1", order=1, label="Product launch", summary="Launch discussion",
            color="#123456", start_seq=1, end_seq=6, start_timestamp_s=0,
            end_timestamp_s=20, initiated_by_speaker_id="S1",
            trigger_utterance_id="U1", turn_count=6, speaker_ids=["S1","S2","S3","S4"]
        )
    )
    state.active_topic_id = "T1"
    state.ideas.append(
        Idea(id="I1", title="Phase launch", summary="Ship in phases",
             originator_id="S1", first_seq=1, first_timestamp_s=0,
             topic_id="T1", status="adopted", supporter_ids=["S1","S2"])
    )
    texts = [
        ("S1", "I think we should launch in phases.", ["New Idea"], ["I1"]),
        ("S2", "I agree, launch in phases.", ["Agreement"], ["I1"]),
        ("S1", "We should adopt this plan.", ["Adoption"], ["I1"]),
        ("S3", "We need to discuss rollout risk.", [], []),
        ("S4", "The timeline needs review.", [], []),
        ("S2", "I disagree, the rollout is not ready.", ["Conflict"], []),
    ]
    for seq, (speaker_id, text, tags, idea_ids) in enumerate(texts, start=1):
        state.utterances.append(
            Utterance(id=f"U{seq}", seq=seq, timestamp_s=seq * 3,
                      duration_s=2, speaker_id=speaker_id, text=text,
                      topic_id="T1", tags=tags, idea_ids=idea_ids)
        )
    state.conflicts.append(
        Conflict(id="C1", topic_id="T1", title="Rollout risk",
                 summary="The rollout is not ready", speaker_a_id="S1",
                 speaker_b_id="S2", utterance_a_id="U1", utterance_b_id="U6",
                 idea_a_id="I1", seq=6, status="open")
    )
    return state


def test_adoption_review_surfaces_evidence_linked_signals():
    result = analyze_decision_reviews(_state())
    review = result["reviews"][0]
    codes = {signal["code"] for signal in review["signals"]}
    assert result["review_method"] == "transparent_rule_based_v1"
    assert review["adoption_seq"] == 3
    assert "rapid_adoption" in codes
    assert review["review_priority"] in {"medium", "high"}
    assert review["evidence_seqs"]


def test_manually_adopted_idea_does_not_invent_adoption_time():
    state = _state()
    state.utterances = [
        utterance for utterance in state.utterances
        if "Adoption" not in utterance.tags
    ]
    result = analyze_decision_reviews(state)
    review = result["reviews"][0]
    assert review["adoption_event_found"] is False
    assert review["adoption_seq"] is None
    signal_codes = {signal["code"] for signal in review["signals"]}
    assert "adoption_event_unavailable" in signal_codes
    assert "rapid_adoption" not in signal_codes


def test_non_adopted_ideas_are_not_scored():
    state = _state()
    state.ideas[0].status = "proposed"
    result = analyze_decision_reviews(state)
    assert result["review_count"] == 0
    assert result["reviews"] == []
