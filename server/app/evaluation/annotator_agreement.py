"""Measure inter-annotator agreement for Synnoia decision-event labels.

Each JSONL record contains one meeting, its transcript turn count, and two
independent event lists. Event matching is one-to-one; Cohen's kappa is
computed separately for exact-turn event presence/absence.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .decision_events import EVENT_TYPES, _match_one_type, _metrics, _validate_event, load_jsonl


def _validate_record(record: Any, index: int) -> dict[str, Any]:
    where = f"dataset record {index}"
    if not isinstance(record, dict):
        raise ValueError(f"{where} must be an object.")

    meeting_id = record.get("meeting_id")
    if not isinstance(meeting_id, str) or not meeting_id.strip():
        raise ValueError(f"{where} requires a non-empty meeting_id.")

    turn_count = record.get("turn_count")
    if isinstance(turn_count, bool) or not isinstance(turn_count, int) or turn_count < 0:
        raise ValueError(f"{where}.turn_count must be a non-negative integer.")

    seq_origin = record.get("seq_origin", 1)
    if isinstance(seq_origin, bool) or seq_origin not in (0, 1):
        raise ValueError(f"{where}.seq_origin must be 0 or 1.")

    annotator_a_id = record.get("annotator_a_id", "annotator_a")
    annotator_b_id = record.get("annotator_b_id", "annotator_b")
    for field, value in (
        ("annotator_a_id", annotator_a_id),
        ("annotator_b_id", annotator_b_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}.{field} must be a non-empty string.")
    if annotator_a_id == annotator_b_id:
        raise ValueError(f"{where} must identify two distinct annotators.")

    raw_a = record.get("annotator_a_events")
    raw_b = record.get("annotator_b_events")
    if not isinstance(raw_a, list):
        raise ValueError(f"{where}.annotator_a_events must be a list.")
    if not isinstance(raw_b, list):
        raise ValueError(f"{where}.annotator_b_events must be a list.")

    upper_seq = seq_origin + turn_count - 1
    lower_seq = seq_origin
    events_a = [
        _validate_event(event, f"{where}.annotator_a_events[{event_index}]")
        for event_index, event in enumerate(raw_a)
    ]
    events_b = [
        _validate_event(event, f"{where}.annotator_b_events[{event_index}]")
        for event_index, event in enumerate(raw_b)
    ]
    for annotator_id, events in ((annotator_a_id, events_a), (annotator_b_id, events_b)):
        for event_index, event in enumerate(events):
            if not lower_seq <= event["seq"] <= upper_seq:
                raise ValueError(
                    f"{where} event {event_index} from {annotator_id} has seq "
                    f"{event['seq']} outside the transcript range "
                    f"{lower_seq}..{upper_seq}."
                )

    return {
        "meeting_id": meeting_id,
        "turn_count": turn_count,
        "seq_origin": seq_origin,
        "annotator_a_id": annotator_a_id,
        "annotator_b_id": annotator_b_id,
        "annotator_a_events": events_a,
        "annotator_b_events": events_b,
    }


def _turn_agreement(
    events_a: list[dict[str, Any]],
    events_b: list[dict[str, Any]],
    *,
    turn_count: int,
    seq_origin: int,
) -> dict[str, Any]:
    """Compute binary event-presence agreement over every turn in a meeting."""
    positions_a = {event["seq"] for event in events_a}
    positions_b = {event["seq"] for event in events_b}
    both_positive = len(positions_a & positions_b)
    a_only = len(positions_a - positions_b)
    b_only = len(positions_b - positions_a)
    both_negative = turn_count - len(positions_a | positions_b)

    if both_negative < 0:
        raise ValueError("Event positions exceed the declared transcript turn count.")

    if turn_count == 0:
        observed = expected = kappa = None
    else:
        observed = (both_positive + both_negative) / turn_count
        p_a = (both_positive + a_only) / turn_count
        p_b = (both_positive + b_only) / turn_count
        expected = p_a * p_b + (1 - p_a) * (1 - p_b)
        kappa = (observed - expected) / (1 - expected) if expected < 1 else None

    return {
        "turns": turn_count,
        "annotator_a_positive_turns": len(positions_a),
        "annotator_b_positive_turns": len(positions_b),
        "both_positive": both_positive,
        "annotator_a_only": a_only,
        "annotator_b_only": b_only,
        "both_negative": both_negative,
        "observed_agreement": round(observed, 4) if observed is not None else None,
        "expected_agreement": round(expected, 4) if expected is not None else None,
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "sequence_range": [seq_origin, seq_origin + turn_count - 1] if turn_count else [],
    }


def evaluate_meeting(
    record: dict[str, Any],
    *,
    seq_tolerance: int = 0,
) -> dict[str, Any]:
    """Evaluate two independent annotators for one meeting."""
    if isinstance(seq_tolerance, bool) or not isinstance(seq_tolerance, int) or seq_tolerance < 0:
        raise ValueError("seq_tolerance must be a non-negative integer.")

    clean = _validate_record(record, 1)
    by_type: dict[str, Any] = {}
    turn_by_type: dict[str, Any] = {}
    all_matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    tp_total = a_total = b_total = 0

    events_a = clean["annotator_a_events"]
    events_b = clean["annotator_b_events"]
    grouped_a = {
        event_type: [event for event in events_a if event["event_type"] == event_type]
        for event_type in EVENT_TYPES
    }
    grouped_b = {
        event_type: [event for event in events_b if event["event_type"] == event_type]
        for event_type in EVENT_TYPES
    }

    for event_type in sorted(EVENT_TYPES):
        group_a = grouped_a[event_type]
        group_b = grouped_b[event_type]
        pairs = _match_one_type(group_a, group_b, seq_tolerance)
        tp = len(pairs)
        by_type[event_type] = _metrics(tp, len(group_a), len(group_b))
        tp_total += tp
        a_total += len(group_a)
        b_total += len(group_b)
        all_matches.extend(
            (group_a[a_index], group_b[b_index])
            for a_index, b_index in pairs
        )
        turn_by_type[event_type] = _turn_agreement(
            group_a,
            group_b,
            turn_count=clean["turn_count"],
            seq_origin=clean["seq_origin"],
        )

    actor_comparable = [
        (event_a, event_b)
        for event_a, event_b in all_matches
        if event_a["actor_speaker_id"] is not None
        and event_b["actor_speaker_id"] is not None
    ]
    actor_correct = sum(
        event_a["actor_speaker_id"] == event_b["actor_speaker_id"]
        for event_a, event_b in actor_comparable
    )

    turn_level = _turn_agreement(
        events_a,
        events_b,
        turn_count=clean["turn_count"],
        seq_origin=clean["seq_origin"],
    )
    turn_level["cohens_kappa"] = None
    # A single binary kappa across all (event type, turn) cells is not the
    # same estimand as the per-type kappas, so only per-type kappa is reported.

    return {
        "meeting_id": clean["meeting_id"],
        "annotators": {
            "a": clean["annotator_a_id"],
            "b": clean["annotator_b_id"],
        },
        "turn_count": clean["turn_count"],
        "event_matching": {
            "sequence_tolerance": seq_tolerance,
            "metrics": _metrics(tp_total, a_total, b_total),
            "by_event_type": by_type,
        },
        "turn_presence_agreement": {
            "by_event_type": turn_by_type,
            "note": (
                "Cohen's kappa uses exact turn positions and binary event presence. "
                "A null kappa means expected agreement is 1 or there are no turns."
            ),
        },
        "actor_identity_agreement": {
            "comparable_matched_events": len(actor_comparable),
            "agreements": actor_correct,
            "disagreements": len(actor_comparable) - actor_correct,
            "agreement": (
                round(actor_correct / len(actor_comparable), 4)
                if actor_comparable else None
            ),
        },
    }


def evaluate_dataset(
    records: Iterable[dict[str, Any]],
    *,
    seq_tolerance: int = 0,
) -> dict[str, Any]:
    """Aggregate pairwise agreement across distinct meeting-level records."""
    if isinstance(seq_tolerance, bool) or not isinstance(seq_tolerance, int) or seq_tolerance < 0:
        raise ValueError("seq_tolerance must be a non-negative integer.")

    per_meeting = []
    seen_meetings: set[str] = set()
    totals_by_type: dict[str, Counter[str]] = {
        event_type: Counter() for event_type in EVENT_TYPES
    }
    total_tp = total_a = total_b = 0
    actor_agreements = actor_comparisons = 0
    turn_counts_by_type: dict[str, Counter[str]] = {
        event_type: Counter() for event_type in EVENT_TYPES
    }

    for index, record in enumerate(records, start=1):
        clean = _validate_record(record, index)
        meeting_id = clean["meeting_id"]
        if meeting_id in seen_meetings:
            raise ValueError(f"Duplicate meeting_id in dataset: {meeting_id}.")
        seen_meetings.add(meeting_id)

        result = evaluate_meeting(clean, seq_tolerance=seq_tolerance)
        per_meeting.append(result)
        matching = result["event_matching"]
        overall = matching["metrics"]
        total_tp += overall["true_positives"]
        total_a += overall["predicted_events"]
        total_b += overall["gold_events"]

        for event_type, metrics in matching["by_event_type"].items():
            counts = totals_by_type[event_type]
            counts["tp"] += metrics["true_positives"]
            counts["a"] += metrics["predicted_events"]
            counts["b"] += metrics["gold_events"]

            agreement = result["turn_presence_agreement"]["by_event_type"][event_type]
            turn_counts = turn_counts_by_type[event_type]
            for field in (
                "turns",
                "both_positive",
                "annotator_a_only",
                "annotator_b_only",
                "both_negative",
                "annotator_a_positive_turns",
                "annotator_b_positive_turns",
            ):
                turn_counts[field] += agreement[field]

        actor = result["actor_identity_agreement"]
        actor_agreements += actor["agreements"]
        actor_comparisons += actor["comparable_matched_events"]

    pooled_turn_agreement = {}
    for event_type, counts in sorted(turn_counts_by_type.items()):
        turns = counts["turns"]
        both_positive = counts["both_positive"]
        a_only = counts["annotator_a_only"]
        b_only = counts["annotator_b_only"]
        both_negative = counts["both_negative"]
        if turns:
            observed = (both_positive + both_negative) / turns
            p_a = (both_positive + a_only) / turns
            p_b = (both_positive + b_only) / turns
            expected = p_a * p_b + (1 - p_a) * (1 - p_b)
            kappa = (observed - expected) / (1 - expected) if expected < 1 else None
        else:
            observed = expected = kappa = None
        pooled_turn_agreement[event_type] = {
            **dict(counts),
            "observed_agreement": round(observed, 4) if observed is not None else None,
            "expected_agreement": round(expected, 4) if expected is not None else None,
            "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        }

    return {
        "schema_version": "1.0",
        "meeting_count": len(per_meeting),
        "sequence_tolerance": seq_tolerance,
        "event_matching": {
            "metrics": _metrics(total_tp, total_a, total_b),
            "by_event_type": {
                event_type: _metrics(
                    counts["tp"], counts["a"], counts["b"]
                )
                for event_type, counts in sorted(totals_by_type.items())
            },
        },
        "turn_presence_agreement": {
            "by_event_type": pooled_turn_agreement,
            "note": (
                "Cohen's kappa is pooled across transcript turns within each event "
                "type. It uses exact sequence equality, independently of event-match "
                "sequence_tolerance."
            ),
        },
        "actor_identity_agreement": {
            "comparable_matched_events": actor_comparisons,
            "agreements": actor_agreements,
            "disagreements": actor_comparisons - actor_agreements,
            "agreement": (
                round(actor_agreements / actor_comparisons, 4)
                if actor_comparisons else None
            ),
        },
        "per_meeting": per_meeting,
        "interpretation": (
            "This report measures agreement between two human annotation sets. "
            "It does not measure model accuracy, consensus, decision quality, "
            "fairness, or participant intent."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure inter-annotator agreement for Synnoia decision events."
    )
    parser.add_argument(
        "dataset",
        help="JSONL file with turn_count and two independent annotation event lists.",
    )
    parser.add_argument(
        "--seq-tolerance",
        type=int,
        default=0,
        help="Maximum turn difference for one-to-one event matching (default: 0).",
    )
    parser.add_argument(
        "--output",
        help="Optional path for writing the JSON report; also prints to stdout.",
    )
    args = parser.parse_args(argv)
    try:
        report = evaluate_dataset(
            load_jsonl(args.dataset),
            seq_tolerance=args.seq_tolerance,
        )
    except (OSError, ValueError) as exc:
        print(f"Agreement evaluation failed: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
