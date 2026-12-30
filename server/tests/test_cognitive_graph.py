"""Tests for the provenance-aware cognitive graph projection."""

from app.analyzer.cognitive_graph import build_cognitive_graph
from app.demo_data import build_demo_meeting


def test_cognitive_graph_contains_meeting_entities_and_relationships():
    state = build_demo_meeting()
    graph = build_cognitive_graph(state)

    node_ids = {node["id"] for node in graph["nodes"]}
    node_types = {node["type"] for node in graph["nodes"]}
    edge_types = {edge["kind"] for edge in graph["edges"]}

    assert graph["schema_version"] == "1.0"
    assert graph["meeting_id"] == state.id
    assert {"meeting", "speaker", "topic", "utterance", "idea", "conflict"} <= node_types
    assert {"spoke", "about_topic", "proposed", "speaker_influence"} <= edge_types
    assert graph["counts"]["nodes"] == len(graph["nodes"])
    assert graph["counts"]["edges"] == len(graph["edges"])

    for edge in graph["edges"]:
        assert edge["source"] in node_ids
        assert edge["target"] in node_ids
        assert edge["source"] != edge["target"]
        assert isinstance(edge["evidence_seqs"], list)
        assert isinstance(edge["evidence_utterance_ids"], list)

    spoken_edges = [edge for edge in graph["edges"] if edge["kind"] == "spoke"]
    assert len(spoken_edges) == len(state.utterances)
    assert all(edge["evidence_seqs"] for edge in spoken_edges)


def test_cognitive_graph_is_deterministic_for_unchanged_state():
    state = build_demo_meeting()
    assert build_cognitive_graph(state) == build_cognitive_graph(state)


def test_cognitive_graph_omits_dangling_relationships():
    state = build_demo_meeting()
    state.ideas[0].supporter_ids.append("missing-speaker")
    state.ideas[0].parent_idea_id = "missing-parent"
    state.conflicts[0].idea_a_id = "missing-idea"

    graph = build_cognitive_graph(state)
    node_ids = {node["id"] for node in graph["nodes"]}
    assert all(edge["source"] in node_ids and edge["target"] in node_ids for edge in graph["edges"])


def test_decision_events_appear_as_provenance_graph_nodes_and_edges():
    from app.models import DecisionEvent

    state = build_demo_meeting()
    idea = state.ideas[0]
    utterance = next(
        item for item in state.utterances if item.seq == idea.first_seq
    )
    state.decision_events.append(
        DecisionEvent(
            id="TEST-EVENT-IDEA-PROPOSED",
            seq=utterance.seq,
            timestamp_s=utterance.timestamp_s,
            recorded_at="2026-12-30T05:00:00+00:00",
            event_type="idea_proposed",
            actor_speaker_id=idea.originator_id,
            actor_speaker_name=next(
                speaker.name for speaker in state.speakers
                if speaker.id == idea.originator_id
            ),
            idea_id=idea.id,
            utterance_id=utterance.id,
            source="analyzer",
            details={"idea_title": idea.title},
        )
    )

    graph = build_cognitive_graph(state)
    event_node = next(
        node for node in graph["nodes"]
        if node["id"] == "decision_event:TEST-EVENT-IDEA-PROPOSED"
    )
    assert event_node["type"] == "decision_event"
    assert event_node["data"]["event_type"] == "idea_proposed"
    assert event_node["data"]["source"] == "analyzer"
    assert event_node["temporal"] == {
        "start_seq": utterance.seq,
        "end_seq": utterance.seq,
    }

    event_edges = [
        edge for edge in graph["edges"]
        if edge["source"] == "decision_event:TEST-EVENT-IDEA-PROPOSED"
        or edge["target"] == "decision_event:TEST-EVENT-IDEA-PROPOSED"
    ]
    edge_kinds = {edge["kind"] for edge in event_edges}
    assert {
        "recorded_decision_event",
        "performed_decision_event",
        "affects_idea",
        "grounded_in",
    } <= edge_kinds
    assert all(
        edge["source"] in {node["id"] for node in graph["nodes"]}
        and edge["target"] in {node["id"] for node in graph["nodes"]}
        for edge in graph["edges"]
    )


def test_historical_graph_excludes_decision_events_after_prefix():
    from app.models import DecisionEvent

    state = build_demo_meeting()
    first_idea = state.ideas[0]
    first_utterance = next(
        item for item in state.utterances if item.seq == first_idea.first_seq
    )
    latest_utterance = max(state.utterances, key=lambda item: item.seq)
    state.decision_events.extend([
        DecisionEvent(
            id="TEST-EARLY",
            seq=first_utterance.seq,
            timestamp_s=first_utterance.timestamp_s,
            event_type="idea_proposed",
            actor_speaker_id=first_idea.originator_id,
            idea_id=first_idea.id,
            utterance_id=first_utterance.id,
            source="analyzer",
        ),
        DecisionEvent(
            id="TEST-LATE",
            seq=latest_utterance.seq,
            timestamp_s=latest_utterance.timestamp_s,
            event_type="idea_status_changed",
            idea_id=first_idea.id,
            from_status="proposed",
            to_status="rejected",
            source="manual",
        ),
    ])

    graph = build_cognitive_graph(state, through_seq=first_utterance.seq)
    event_node_ids = {
        node["id"] for node in graph["nodes"]
        if node["type"] == "decision_event"
    }

    assert "decision_event:TEST-EARLY" in event_node_ids
    if latest_utterance.seq > first_utterance.seq:
        assert "decision_event:TEST-LATE" not in event_node_ids
    assert graph["snapshot"]["decision_event_history_available"] is True


def test_manual_conflict_event_links_conflict_without_fake_transcript_edge():
    from app.models import DecisionEvent

    state = build_demo_meeting()
    conflict = state.conflicts[0]
    actor_id = conflict.speaker_b_id
    actor_name = next(
        speaker.name for speaker in state.speakers
        if speaker.id == actor_id
    )
    state.decision_events.append(
        DecisionEvent(
            id="D-manual",
            seq=conflict.seq,
            timestamp_s=(
                next(
                    item.timestamp_s + item.duration_s
                    for item in state.utterances
                    if item.seq == conflict.seq
                )
            ),
            event_type="conflict_status_changed",
            actor_speaker_id=actor_id,
            actor_speaker_name=actor_name,
            conflict_id=conflict.id,
            from_status="open",
            to_status="resolved",
            source="manual",
            details={"resolution_note": "The group agreed on a mitigation."},
        )
    )

    graph = build_cognitive_graph(state)
    event_node = next(
        node for node in graph["nodes"]
        if node["id"] == "decision_event:D-manual"
    )
    assert event_node["data"]["source"] == "manual"
    assert event_node["data"]["utterance_id"] is None
    assert event_node["data"]["from_status"] == "open"
    assert event_node["data"]["to_status"] == "resolved"

    event_edges = [
        edge for edge in graph["edges"]
        if edge["source"] == "decision_event:D-manual"
        or edge["target"] == "decision_event:D-manual"
    ]
    edge_kinds = {edge["kind"] for edge in event_edges}
    assert "affects_conflict" in edge_kinds
    assert "performed_decision_event" in edge_kinds
    assert "grounded_in" not in edge_kinds
    assert all(not edge["evidence_seqs"] for edge in event_edges)
    assert all(not edge["evidence_utterance_ids"] for edge in event_edges)
    assert all(not edge["evidence_seqs"] for edge in event_edges)
    assert all(not edge["evidence_utterance_ids"] for edge in event_edges)


def test_conflict_between_two_ideas_creates_contradiction_edge():
    state = build_demo_meeting()
    conflict = next(
        (item for item in state.conflicts if item.idea_a_id and item.idea_b_id and item.idea_a_id != item.idea_b_id),
        None,
    )
    if conflict is None:
        # Keep the test independent of demo transcript composition.
        from app.models import Conflict
        if len(state.ideas) < 2 or len(state.utterances) < 2:
            return
        conflict = Conflict(
            id="C-test",
            topic_id=state.ideas[0].topic_id,
            title="Test contradiction",
            summary="Two alternatives conflict",
            speaker_a_id=state.ideas[0].originator_id,
            speaker_b_id=state.ideas[1].originator_id,
            utterance_a_id=state.utterances[0].id,
            utterance_b_id=state.utterances[1].id,
            idea_a_id=state.ideas[0].id,
            idea_b_id=state.ideas[1].id,
            seq=state.utterances[1].seq,
        )
        state.conflicts.append(conflict)
    graph = build_cognitive_graph(state)
    assert any(edge["kind"] == "contradicts" for edge in graph["edges"])
