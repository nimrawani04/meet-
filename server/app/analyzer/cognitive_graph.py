"""Deterministic, provenance-aware cognitive graph projection for a meeting.

The graph is derived from existing structured meeting state. It does not infer
unsupported relationships: every edge is grounded in a stored ID, turn sequence,
or existing influence edge. The projection is computed on demand and is not
persisted as a second source of truth.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..models import MeetingState


def _count_by(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[str(item.get(key, "unknown"))] += 1
    return dict(sorted(counts.items()))


def build_cognitive_graph(state: MeetingState) -> dict[str, Any]:
    """Return a JSON-serializable graph of meeting entities and evidenced relations."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    node_ids: set[str] = set()
    edge_index: dict[tuple[str, str, str], dict[str, Any]] = {}

    def add_node(node_id: str, node_type: str, label: str, data: dict[str, Any]) -> None:
        if node_id in node_ids:
            return
        node_ids.add(node_id)
        nodes.append({"id": node_id, "type": node_type, "label": label, "data": data})

    def add_edge(
        source: str,
        target: str,
        kind: str,
        label: str,
        *,
        seq: int | None = None,
        utterance_id: str | None = None,
        weight: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if source not in node_ids or target not in node_ids or source == target:
            return
        key = (source, target, kind)
        edge = edge_index.get(key)
        if edge is None:
            edge = {
                "id": f"edge-{len(edges) + 1}",
                "source": source,
                "target": target,
                "kind": kind,
                "label": label,
                "evidence_seqs": [],
                "evidence_utterance_ids": [],
                "metadata": {},
            }
            if weight is not None:
                edge["weight"] = weight
            edge_index[key] = edge
            edges.append(edge)
        if seq is not None and seq not in edge["evidence_seqs"]:
            edge["evidence_seqs"].append(seq)
        if utterance_id and utterance_id not in edge["evidence_utterance_ids"]:
            edge["evidence_utterance_ids"].append(utterance_id)
        if weight is not None:
            edge["weight"] = max(float(edge.get("weight", weight)), weight)
        if metadata:
            edge["metadata"].update(metadata)

    meeting_node = f"meeting:{state.id}"
    add_node(
        meeting_node,
        "meeting",
        state.title,
        {"meeting_id": state.id, "status": state.status, "created_at": state.created_at},
    )

    speakers = {speaker.id: speaker for speaker in state.speakers}
    topics = {topic.id: topic for topic in state.topics}
    ideas = {idea.id: idea for idea in state.ideas}
    utterances = {utterance.id: utterance for utterance in state.utterances}
    utterance_by_seq = {utterance.seq: utterance for utterance in state.utterances}

    for speaker in state.speakers:
        speaker_node = f"speaker:{speaker.id}"
        add_node(
            speaker_node,
            "speaker",
            speaker.name,
            {"speaker_id": speaker.id, "role": speaker.role, "color": speaker.color},
        )
        add_edge(meeting_node, speaker_node, "has_participant", "Participant")

    for topic in state.topics:
        topic_node = f"topic:{topic.id}"
        add_node(
            topic_node,
            "topic",
            topic.label,
            {
                "topic_id": topic.id,
                "order": topic.order,
                "start_seq": topic.start_seq,
                "end_seq": topic.end_seq,
            },
        )
        add_edge(meeting_node, topic_node, "has_topic", "Agenda topic")
        if topic.initiated_by_speaker_id in speakers:
            add_edge(
                f"speaker:{topic.initiated_by_speaker_id}",
                topic_node,
                "initiated",
                "Initiated topic",
                seq=topic.start_seq,
                utterance_id=(
                    topic.trigger_utterance_id
                    if topic.trigger_utterance_id in utterances
                    else None
                ),
            )

    for idea in state.ideas:
        idea_node = f"idea:{idea.id}"
        add_node(
            idea_node,
            "idea",
            idea.title,
            {
                "idea_id": idea.id,
                "summary": idea.summary,
                "status": idea.status,
                "originator_id": idea.originator_id,
                "topic_id": idea.topic_id,
                "parent_idea_id": idea.parent_idea_id,
            },
        )
        origin_turn = utterance_by_seq.get(idea.first_seq)
        if idea.originator_id in speakers:
            add_edge(
                f"speaker:{idea.originator_id}",
                idea_node,
                "proposed",
                "Proposed idea",
                seq=idea.first_seq,
                utterance_id=origin_turn.id if origin_turn else None,
            )
        if idea.topic_id in topics:
            add_edge(f"topic:{idea.topic_id}", idea_node, "contains_idea", "Contains idea")
        if idea.parent_idea_id in ideas:
            add_edge(
                f"idea:{idea.parent_idea_id}",
                idea_node,
                "refined_into",
                "Refined into",
                seq=idea.first_seq,
                utterance_id=origin_turn.id if origin_turn else None,
            )

        for supporter_id in idea.supporter_ids:
            if supporter_id in speakers and supporter_id != idea.originator_id:
                evidence = [
                    item for item in state.utterances
                    if item.speaker_id == supporter_id and idea.id in item.idea_ids
                ]
                add_edge(
                    f"speaker:{supporter_id}",
                    idea_node,
                    "supports",
                    "Supports idea",
                    seq=evidence[-1].seq if evidence else None,
                    utterance_id=evidence[-1].id if evidence else None,
                )
        for refiner_id in idea.refined_by_ids:
            if refiner_id in speakers and refiner_id != idea.originator_id:
                evidence = [
                    item for item in state.utterances
                    if item.speaker_id == refiner_id and idea.id in item.idea_ids
                ]
                add_edge(
                    f"speaker:{refiner_id}",
                    idea_node,
                    "refines",
                    "Builds on idea",
                    seq=evidence[-1].seq if evidence else None,
                    utterance_id=evidence[-1].id if evidence else None,
                )
        for opponent_id in idea.opponent_ids:
            if opponent_id in speakers and opponent_id != idea.originator_id:
                evidence = [
                    item for item in state.utterances
                    if item.speaker_id == opponent_id and idea.id in item.idea_ids
                ]
                add_edge(
                    f"speaker:{opponent_id}",
                    idea_node,
                    "opposes",
                    "Opposes idea",
                    seq=evidence[-1].seq if evidence else None,
                    utterance_id=evidence[-1].id if evidence else None,
                )

    for utterance in state.utterances:
        utterance_node = f"utterance:{utterance.id}"
        add_node(
            utterance_node,
            "utterance",
            utterance.text[:120],
            {
                "utterance_id": utterance.id,
                "seq": utterance.seq,
                "timestamp_s": utterance.timestamp_s,
                "text": utterance.text,
                "speaker_id": utterance.speaker_id,
                "topic_id": utterance.topic_id,
                "tags": list(utterance.tags),
            },
        )
        if utterance.speaker_id in speakers:
            add_edge(
                f"speaker:{utterance.speaker_id}",
                utterance_node,
                "spoke",
                "Spoke",
                seq=utterance.seq,
                utterance_id=utterance.id,
            )
        if utterance.topic_id in topics:
            add_edge(
                utterance_node,
                f"topic:{utterance.topic_id}",
                "about_topic",
                "Discussed topic",
                seq=utterance.seq,
                utterance_id=utterance.id,
            )
        for idea_id in utterance.idea_ids:
            if idea_id in ideas:
                add_edge(
                    utterance_node,
                    f"idea:{idea_id}",
                    "references_idea",
                    "References idea",
                    seq=utterance.seq,
                    utterance_id=utterance.id,
                )

    for conflict in state.conflicts:
        conflict_node = f"conflict:{conflict.id}"
        add_node(
            conflict_node,
            "conflict",
            conflict.title,
            {
                "conflict_id": conflict.id,
                "summary": conflict.summary,
                "status": conflict.status,
                "severity": conflict.severity,
                "seq": conflict.seq,
                "resolution_note": conflict.resolution_note,
            },
        )
        add_edge(meeting_node, conflict_node, "recorded_conflict", "Recorded conflict")
        for speaker_id in dict.fromkeys((conflict.speaker_a_id, conflict.speaker_b_id)):
            if speaker_id in speakers:
                add_edge(
                    f"speaker:{speaker_id}",
                    conflict_node,
                    "participated_in",
                    "Conflict participant",
                    seq=conflict.seq,
                )

        idea_a = conflict.idea_a_id if conflict.idea_a_id in ideas else None
        idea_b = conflict.idea_b_id if conflict.idea_b_id in ideas else None
        if idea_a and idea_b and idea_a != idea_b:
            add_edge(
                f"idea:{idea_a}",
                f"idea:{idea_b}",
                "contradicts",
                "Contradicts",
                seq=conflict.seq,
                metadata={"conflict_id": conflict.id},
            )
        else:
            disputed_idea = idea_a or idea_b
            if disputed_idea:
                add_edge(
                    conflict_node,
                    f"idea:{disputed_idea}",
                    "disputes",
                    "Disputes idea",
                    seq=conflict.seq,
                )

        for utterance_id in dict.fromkeys((conflict.utterance_a_id, conflict.utterance_b_id)):
            if utterance_id in utterances:
                add_edge(
                    conflict_node,
                    f"utterance:{utterance_id}",
                    "evidenced_by",
                    "Conflict evidence",
                    seq=utterances[utterance_id].seq,
                    utterance_id=utterance_id,
                )

    for influence in state.influence_edges:
        if (
            influence.source_speaker_id not in speakers
            or influence.target_speaker_id not in speakers
        ):
            continue
        for seq in influence.evidence_seqs or [None]:
            evidence = utterance_by_seq.get(seq) if seq is not None else None
            add_edge(
                f"speaker:{influence.source_speaker_id}",
                f"speaker:{influence.target_speaker_id}",
                "speaker_influence",
                influence.label,
                seq=seq,
                utterance_id=evidence.id if evidence else None,
                weight=influence.weight,
                metadata={"influence_kind": influence.kind},
            )

    return {
        "schema_version": "1.0",
        "meeting_id": state.id,
        "nodes": nodes,
        "edges": edges,
        "counts": {
            "nodes": len(nodes),
            "edges": len(edges),
            "by_node_type": _count_by(nodes, "type"),
            "by_edge_type": _count_by(edges, "kind"),
        },
    }
