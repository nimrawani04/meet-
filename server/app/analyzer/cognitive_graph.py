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


def _build_current_cognitive_graph(state: MeetingState) -> dict[str, Any]:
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

    # Decision events are first-class graph entities. Their relationships point
    # back to the exact actor, idea/conflict, and utterance captured by the ledger.
    event_labels = {
        "idea_proposed": "Idea proposed",
        "idea_supported": "Idea supported",
        "idea_refined": "Idea refined",
        "idea_adopted": "Idea adopted",
        "idea_compromised": "Idea compromised",
        "idea_status_changed": "Idea status changed",
        "conflict_detected": "Conflict detected",
        "conflict_status_changed": "Conflict status changed",
    }
    for decision_event in state.decision_events:
        event_node = f"decision_event:{decision_event.id}"
        # Transcript evidence is attached only to analyzer events that reference
        # an utterance actually present in this graph. Manual edits retain their
        # event sequence/time on the node, not as transcript evidence on edges.
        evidence_seq = (
            decision_event.seq
            if decision_event.source == "analyzer"
            and decision_event.utterance_id in utterances
            else None
        )
        event_metadata = {
            "event_seq": decision_event.seq,
            "event_source": decision_event.source,
        }
        label = event_labels.get(
            decision_event.event_type,
            decision_event.event_type.replace("_", " ").title(),
        )
        add_node(
            event_node,
            "decision_event",
            label,
            {
                "decision_event_id": decision_event.id,
                "event_type": decision_event.event_type,
                "seq": decision_event.seq,
                "timestamp_s": decision_event.timestamp_s,
                "recorded_at": decision_event.recorded_at,
                "source": decision_event.source,
                "actor_speaker_id": decision_event.actor_speaker_id,
                "actor_speaker_name": decision_event.actor_speaker_name,
                "idea_id": decision_event.idea_id,
                "conflict_id": decision_event.conflict_id,
                "utterance_id": decision_event.utterance_id,
                "from_status": decision_event.from_status,
                "to_status": decision_event.to_status,
                "details": dict(decision_event.details),
            },
        )
        add_edge(
            meeting_node,
            event_node,
            "recorded_decision_event",
            "Recorded decision event",
            seq=evidence_seq,
            utterance_id=decision_event.utterance_id if evidence_seq is not None else None,
            metadata=event_metadata,
        )
        if decision_event.actor_speaker_id in speakers:
            add_edge(
                f"speaker:{decision_event.actor_speaker_id}",
                event_node,
                "performed_decision_event",
                "Actor",
                seq=evidence_seq,
                utterance_id=decision_event.utterance_id if evidence_seq is not None else None,
                metadata={
                    **event_metadata,
                    "actor_name_snapshot": decision_event.actor_speaker_name,
                },
            )
        if decision_event.idea_id in ideas:
            add_edge(
                event_node,
                f"idea:{decision_event.idea_id}",
                "affects_idea",
                "Affects idea",
                seq=evidence_seq,
                utterance_id=decision_event.utterance_id if evidence_seq is not None else None,
                metadata=event_metadata,
            )
        if decision_event.conflict_id in {
            item.id for item in state.conflicts
        }:
            add_edge(
                event_node,
                f"conflict:{decision_event.conflict_id}",
                "affects_conflict",
                "Affects conflict",
                seq=evidence_seq,
                utterance_id=decision_event.utterance_id if evidence_seq is not None else None,
                metadata=event_metadata,
            )
        if evidence_seq is not None and decision_event.utterance_id in utterances:
            add_edge(
                event_node,
                f"utterance:{decision_event.utterance_id}",
                "grounded_in",
                "Transcript evidence",
                seq=decision_event.seq,
                utterance_id=decision_event.utterance_id,
                metadata={"source": decision_event.source},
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

    latest_seq = max((item.seq for item in state.utterances), default=0)
    speaker_seq: dict[str, list[int]] = {}
    for utterance in state.utterances:
        speaker_seq.setdefault(utterance.speaker_id, []).append(utterance.seq)

    for node in nodes:
        data = node["data"]
        node_type = node["type"]
        if node_type == "meeting":
            temporal = {"start_seq": 1 if latest_seq else None, "end_seq": latest_seq or None}
        elif node_type == "speaker":
            seqs = speaker_seq.get(data["speaker_id"], [])
            temporal = {
                "start_seq": min(seqs) if seqs else None,
                "end_seq": max(seqs) if seqs else None,
            }
        elif node_type == "topic":
            temporal = {"start_seq": data.get("start_seq"), "end_seq": data.get("end_seq")}
        elif node_type == "idea":
            temporal = {"start_seq": next(
                (item.first_seq for item in state.ideas if item.id == data["idea_id"]), None
            ), "end_seq": None}
        elif node_type == "utterance":
            temporal = {"start_seq": data.get("seq"), "end_seq": data.get("seq")}
        elif node_type == "conflict":
            temporal = {"start_seq": data.get("seq"), "end_seq": data.get("seq")}
        elif node_type == "decision_event":
            temporal = {"start_seq": data.get("seq"), "end_seq": data.get("seq")}
        else:
            temporal = {"start_seq": None, "end_seq": None}
        node["temporal"] = temporal

    for edge in edges:
        seqs = edge.get("evidence_seqs", [])
        edge["temporal"] = {
            "start_seq": min(seqs) if seqs else None,
            "end_seq": max(seqs) if seqs else None,
        }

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


def build_cognitive_graph(
    state: MeetingState,
    through_seq: int | None = None,
) -> dict[str, Any]:
    """Build a latest or prefix graph, preserving evidence available by a turn.

    For historical prefixes, mutable idea/conflict statuses are deliberately
    suppressed because the current schema does not retain status-change events.
    """
    if through_seq is None:
        graph = _build_current_cognitive_graph(state)
        graph["snapshot"] = {
            "through_seq": max((item.seq for item in state.utterances), default=0),
            "recorded_through_seq": max((item.seq for item in state.utterances), default=0),
            "is_current": True,
            "status_history_available": False,
            "decision_event_history_available": bool(state.decision_events),
        }
        return graph

    max_seq = max((item.seq for item in state.utterances), default=0)
    if through_seq < 1 or through_seq > max_seq:
        raise ValueError(
            f"through_seq must be between 1 and the latest recorded turn ({max_seq})."
        )

    prefix = state.model_copy(deep=True)
    prefix.utterances = [item for item in prefix.utterances if item.seq <= through_seq]
    observed_speakers = {item.speaker_id for item in prefix.utterances}
    prefix.speakers = [
        speaker for speaker in prefix.speakers if speaker.id in observed_speakers
    ]

    prefix.topics = [
        topic for topic in prefix.topics if topic.start_seq <= through_seq
    ]
    for topic in prefix.topics:
        topic.end_seq = min(topic.end_seq, through_seq)
        topic.end_timestamp_s = min(
            topic.end_timestamp_s,
            max((item.timestamp_s + item.duration_s for item in prefix.utterances
                 if item.topic_id == topic.id), default=topic.end_timestamp_s),
        )
        topic.speaker_ids = list(dict.fromkeys(
            item.speaker_id for item in prefix.utterances if item.topic_id == topic.id
        ))
    valid_topic_ids = {item.id for item in prefix.topics}
    prefix.active_topic_id = (
        state.active_topic_id if state.active_topic_id in valid_topic_ids
        else (prefix.topics[-1].id if prefix.topics else None)
    )

    prefix.ideas = [
        idea for idea in prefix.ideas if idea.first_seq <= through_seq
    ]
    valid_idea_ids = {item.id for item in prefix.ideas}
    observed_turns_by_idea: dict[str, list[Any]] = {}
    for utterance in prefix.utterances:
        for idea_id in utterance.idea_ids:
            if idea_id in valid_idea_ids:
                observed_turns_by_idea.setdefault(idea_id, []).append(utterance)

    prefix.conflicts = [
        item for item in prefix.conflicts if item.seq <= through_seq
    ]
    # Decision history is filtered using the event's recorded transcript sequence.
    # Manual changes share the latest sequence but remain marked as manual in data.
    prefix.decision_events = [
        item for item in prefix.decision_events if item.seq <= through_seq
    ]
    for idea in prefix.ideas:
        idea.supporter_ids = [idea.originator_id] + list(dict.fromkeys(
            item.speaker_id
            for item in observed_turns_by_idea.get(idea.id, [])
            if item.speaker_id != idea.originator_id
            and any(tag in item.tags for tag in ("Agreement", "Adoption", "Builds On"))
        ))
        idea.refined_by_ids = list(dict.fromkeys(
            item.speaker_id
            for item in observed_turns_by_idea.get(idea.id, [])
            if "Builds On" in item.tags and item.speaker_id != idea.originator_id
        ))
        idea.opponent_ids = list(dict.fromkeys(
            conflict.speaker_b_id
            for conflict in prefix.conflicts
            if idea.id in {conflict.idea_a_id, conflict.idea_b_id}
            and conflict.speaker_b_id != idea.originator_id
        ))
        if idea.parent_idea_id not in valid_idea_ids:
            idea.parent_idea_id = None

    prefix.influence_edges = [
        edge.model_copy(update={
            "evidence_seqs": [
                seq for seq in edge.evidence_seqs if seq <= through_seq
            ]
        })
        for edge in prefix.influence_edges
        if any(seq <= through_seq for seq in edge.evidence_seqs)
        and edge.source_speaker_id in observed_speakers
        and edge.target_speaker_id in observed_speakers
    ]

    graph = _build_current_cognitive_graph(prefix)
    graph["snapshot"] = {
        "through_seq": through_seq,
        "recorded_through_seq": max_seq,
        "is_current": through_seq == max_seq,
        "status_history_available": False,
        "decision_event_history_available": bool(prefix.decision_events),
    }
    if through_seq < max_seq:
        for node in graph["nodes"]:
            if node["type"] in {"idea", "conflict", "meeting"}:
                node["data"]["status"] = None
                node["data"]["status_temporal_scope"] = (
                    "Current status is not reconstructed for historical prefixes."
                )
            if node["type"] == "conflict":
                node["data"]["resolution_note"] = None
            if node["type"] == "idea":
                node["data"]["parent_idea_id"] = node["data"].get("parent_idea_id")
        for edge in graph["edges"]:
            if edge["kind"] == "speaker_influence":
                # InfluenceEdge stores an aggregate current weight rather than
                # per-event deltas, so historical values cannot be reconstructed.
                edge["weight"] = None
                edge["metadata"]["weight_temporal_scope"] = (
                    "Aggregate influence weight is current-only."
                )
    return graph


def build_graph_timeline(
    state: MeetingState,
    step: int = 5,
) -> dict[str, Any]:
    """Return compact graph deltas at sequential turn prefixes."""
    if step < 1:
        raise ValueError("step must be at least 1.")

    max_seq = max((item.seq for item in state.utterances), default=0)
    if max_seq == 0:
        graph = build_cognitive_graph(state)
        return {
            "meeting_id": state.id,
            "step": step,
            "snapshots": [{
                "through_seq": 0,
                "node_count": graph["counts"]["nodes"],
                "edge_count": graph["counts"]["edges"],
                "nodes_added": graph["nodes"],
                "nodes_updated": [],
                "edges_added": graph["edges"],
                "edges_updated": [],
            }],
        }

    points = list(range(1, max_seq + 1, step))
    if not points or points[-1] != max_seq:
        points.append(max_seq)

    previous_nodes: dict[str, dict[str, Any]] = {}
    previous_edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    snapshots: list[dict[str, Any]] = []

    for point in points:
        graph = build_cognitive_graph(state, through_seq=point)
        current_nodes = {item["id"]: item for item in graph["nodes"]}
        current_edges = {
            (item["source"], item["target"], item["kind"]): item
            for item in graph["edges"]
        }
        nodes_added = [
            item for node_id, item in current_nodes.items()
            if node_id not in previous_nodes
        ]
        nodes_updated = [
            item for node_id, item in current_nodes.items()
            if node_id in previous_nodes and item != previous_nodes[node_id]
        ]
        edges_added = [
            item for key, item in current_edges.items()
            if key not in previous_edges
        ]
        edges_updated = [
            {
                "source": key[0],
                "target": key[1],
                "kind": key[2],
                "new_evidence_seqs": [
                    seq for seq in edge.get("evidence_seqs", [])
                    if seq not in previous_edges[key].get("evidence_seqs", [])
                ],
                "new_evidence_utterance_ids": [
                    item for item in edge.get("evidence_utterance_ids", [])
                    if item not in previous_edges[key].get("evidence_utterance_ids", [])
                ],
            }
            for key, edge in current_edges.items()
            if key in previous_edges and (
                edge.get("evidence_seqs", []) != previous_edges[key].get("evidence_seqs", [])
                or edge.get("evidence_utterance_ids", []) != previous_edges[key].get("evidence_utterance_ids", [])
            )
        ]
        snapshots.append({
            "through_seq": point,
            "node_count": len(current_nodes),
            "edge_count": len(current_edges),
            "nodes_added": nodes_added,
            "nodes_updated": nodes_updated,
            "edges_added": edges_added,
            "edges_updated": edges_updated,
        })
        previous_nodes = current_nodes
        previous_edges = current_edges

    return {
        "meeting_id": state.id,
        "step": step,
        "snapshot_count": len(snapshots),
        "snapshots": snapshots,
    }
