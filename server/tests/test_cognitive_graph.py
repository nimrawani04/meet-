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
