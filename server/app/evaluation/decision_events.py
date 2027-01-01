"""Evaluate analyzer decision events against human-annotated gold events.

JSONL records contain meeting_id, predicted_events (or meeting_state.decision_events),
and gold_events. Matching requires the same event type and a configurable turn tolerance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

EVENT_TYPES = {
    "idea_proposed",
    "idea_supported",
    "idea_refined",
    "idea_adopted",
    "idea_compromised",
    "idea_status_changed",
    "conflict_detected",
    "conflict_status_changed",
}


def _validate_event(event: Any, where: str) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise ValueError(f"{where} must be a JSON object.")
    event_type = event.get("event_type")
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise ValueError(f"{where}.event_type is unsupported: {event_type!r}.")
    seq = event.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"{where}.seq must be a non-negative integer.")
    timestamp = event.get("timestamp_s")
    if timestamp is not None and (
        isinstance(timestamp, bool)
        or not isinstance(timestamp, (int, float))
        or not math.isfinite(float(timestamp))
        or timestamp < 0
    ):
        raise ValueError(f"{where}.timestamp_s must be finite and non-negative.")
    actor = event.get("actor_speaker_id")
    if actor is not None and not isinstance(actor, str):
        raise ValueError(f"{where}.actor_speaker_id must be a string or null.")
    idea_id = event.get("idea_id")
    conflict_id = event.get("conflict_id")
    if idea_id is not None and not isinstance(idea_id, str):
        raise ValueError(f"{where}.idea_id must be a string or null.")
    if conflict_id is not None and not isinstance(conflict_id, str):
        raise ValueError(f"{where}.conflict_id must be a string or null.")
    return {
        "event_type": event_type,
        "seq": seq,
        "timestamp_s": float(timestamp) if timestamp is not None else None,
        "actor_speaker_id": actor,
        "idea_id": idea_id,
        "conflict_id": conflict_id,
        "id": event.get("id"),
    }


def _metrics(tp: int, predicted: int, gold: int) -> dict[str, Any]:
    fp = predicted - tp
    fn = gold - tp
    precision = tp / predicted if predicted else None
    recall = tp / gold if gold else None
    if predicted == 0 and gold == 0:
        f1 = None
    elif tp == 0:
        f1 = 0.0
    elif precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "predicted_events": predicted,
        "gold_events": gold,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _match_one_type(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    seq_tolerance: int,
) -> list[tuple[int, int]]:
    """Find deterministic maximum-cardinality one-to-one matches."""
    candidates: dict[int, list[int]] = {}
    for pred_index, pred in enumerate(predicted):
        eligible = [
            gold_index
            for gold_index, annotation in enumerate(gold)
            if abs(pred["seq"] - annotation["seq"]) <= seq_tolerance
            and all(
                pred[key] is None
                or annotation[key] is None
                or pred[key] == annotation[key]
                for key in ("idea_id", "conflict_id")
            )
        ]

        def preference(gold_index: int) -> tuple[float, float, int]:
            annotation = gold[gold_index]
            seq_error = abs(pred["seq"] - annotation["seq"])
            time_error = (
                abs(pred["timestamp_s"] - annotation["timestamp_s"])
                if pred["timestamp_s"] is not None
                and annotation["timestamp_s"] is not None
                else math.inf
            )
            return (seq_error, time_error, gold_index)

        candidates[pred_index] = sorted(eligible, key=preference)

    matched_gold_to_pred: dict[int, int] = {}

    def assign(pred_index: int, visited: set[int]) -> bool:
        for gold_index in candidates[pred_index]:
            if gold_index in visited:
                continue
            visited.add(gold_index)
            previous = matched_gold_to_pred.get(gold_index)
            if previous is None or assign(previous, visited):
                matched_gold_to_pred[gold_index] = pred_index
                return True
        return False

    pred_order = sorted(
        range(len(predicted)),
        key=lambda index: (
            predicted[index]["seq"],
            predicted[index]["timestamp_s"]
            if predicted[index]["timestamp_s"] is not None
            else math.inf,
            index,
        ),
    )
    for pred_index in pred_order:
        assign(pred_index, set())

    return sorted(
        ((pred, gold_index) for gold_index, pred in matched_gold_to_pred.items()),
        key=lambda pair: (predicted[pair[0]]["seq"], pair[0], pair[1]),
    )


def evaluate_meeting(
    predicted_events: Iterable[dict[str, Any]],
    gold_events: Iterable[dict[str, Any]],
    *,
    seq_tolerance: int = 0,
) -> dict[str, Any]:
    """Evaluate one meeting and report event, actor, and localization metrics."""
    if isinstance(seq_tolerance, bool) or not isinstance(seq_tolerance, int) or seq_tolerance < 0:
        raise ValueError("seq_tolerance must be a non-negative integer.")

    predicted = [
        _validate_event(event, f"predicted_events[{index}]")
        for index, event in enumerate(predicted_events)
    ]
    gold = [
        _validate_event(event, f"gold_events[{index}]")
        for index, event in enumerate(gold_events)
    ]

    pred_by_type: dict[str, list[dict[str, Any]]] = {}
    gold_by_type: dict[str, list[dict[str, Any]]] = {}
    for event in predicted:
        pred_by_type.setdefault(event["event_type"], []).append(event)
    for event in gold:
        gold_by_type.setdefault(event["event_type"], []).append(event)

    by_type = {}
    all_matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    tp_total = pred_total = gold_total = 0
    for event_type in sorted(set(pred_by_type) | set(gold_by_type)):
        pred_group = pred_by_type.get(event_type, [])
        gold_group = gold_by_type.get(event_type, [])
        pairs = _match_one_type(pred_group, gold_group, seq_tolerance)
        tp = len(pairs)
        tp_total += tp
        pred_total += len(pred_group)
        gold_total += len(gold_group)
        by_type[event_type] = _metrics(tp, len(pred_group), len(gold_group))
        all_matches.extend(
            (pred_group[pred_index], gold_group[gold_index])
            for pred_index, gold_index in pairs
        )

    actor_labeled = [
        pair for pair in all_matches if pair[1]["actor_speaker_id"] is not None
    ]
    actor_correct = sum(
        pred["actor_speaker_id"] == annotation["actor_speaker_id"]
        for pred, annotation in actor_labeled
    )
    seq_errors = [
        abs(pred["seq"] - annotation["seq"])
        for pred, annotation in all_matches
    ]
    time_errors = [
        abs(pred["timestamp_s"] - annotation["timestamp_s"])
        for pred, annotation in all_matches
        if pred["timestamp_s"] is not None
        and annotation["timestamp_s"] is not None
    ]
    matches = [
        {
            "event_type": pred["event_type"],
            "predicted_seq": pred["seq"],
            "gold_seq": annotation["seq"],
            "sequence_error": abs(pred["seq"] - annotation["seq"]),
            "predicted_id": pred["id"],
            "gold_id": annotation["id"],
            "actor_match": (
                pred["actor_speaker_id"] == annotation["actor_speaker_id"]
                if annotation["actor_speaker_id"] is not None
                else None
            ),
            "absolute_time_error_seconds": (
                round(abs(pred["timestamp_s"] - annotation["timestamp_s"]), 3)
                if pred["timestamp_s"] is not None
                and annotation["timestamp_s"] is not None
                else None
            ),
        }
        for pred, annotation in all_matches
    ]

    return {
        "metrics": _metrics(tp_total, pred_total, gold_total),
        "by_event_type": by_type,
        "actor_identity": {
            "comparable_matches": len(actor_labeled),
            "correct": actor_correct,
            "accuracy": (
                round(actor_correct / len(actor_labeled), 4)
                if actor_labeled else None
            ),
        },
        "localization": {
            "matched_events_with_sequence": len(seq_errors),
            "mean_absolute_sequence_error": (
                round(sum(seq_errors) / len(seq_errors), 4)
                if seq_errors else None
            ),
            "matched_events_with_timestamps": len(time_errors),
            "mean_absolute_time_error_seconds": (
                round(sum(time_errors) / len(time_errors), 4)
                if time_errors else None
            ),
        },
        "matches": matches,
    }


def evaluate_dataset(
    records: Iterable[dict[str, Any]],
    *,
    seq_tolerance: int = 0,
) -> dict[str, Any]:
    """Aggregate evaluation results across meeting-level dataset records."""
    if isinstance(seq_tolerance, bool) or not isinstance(seq_tolerance, int) or seq_tolerance < 0:
        raise ValueError("seq_tolerance must be a non-negative integer.")
    per_meeting = []
    counts_by_type: dict[str, Counter[str]] = {}
    tp_total = pred_total = gold_total = 0
    actor_correct = actor_count = 0
    seq_error_sum = seq_error_count = 0
    time_error_sum = time_error_count = 0

    for line_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"dataset record {line_number} must be an object.")
        meeting_id = record.get("meeting_id")
        if not isinstance(meeting_id, str) or not meeting_id.strip():
            raise ValueError(f"dataset record {line_number} requires meeting_id.")
        predictions = record.get("predicted_events")
        if predictions is None and isinstance(record.get("meeting_state"), dict):
            predictions = record["meeting_state"].get("decision_events", [])
        annotations = record.get("gold_events")
        if not isinstance(predictions, list):
            raise ValueError(
                f"dataset record {line_number} requires predicted_events "
                "or meeting_state.decision_events."
            )
        if not isinstance(annotations, list):
            raise ValueError(f"dataset record {line_number} requires gold_events.")

        result = evaluate_meeting(
            predictions,
            annotations,
            seq_tolerance=seq_tolerance,
        )
        per_meeting.append({"meeting_id": meeting_id, **result})
        metrics = result["metrics"]
        tp_total += metrics["true_positives"]
        pred_total += metrics["predicted_events"]
        gold_total += metrics["gold_events"]

        for event_type, values in result["by_event_type"].items():
            counter = counts_by_type.setdefault(event_type, Counter())
            counter["tp"] += values["true_positives"]
            counter["predicted"] += values["predicted_events"]
            counter["gold"] += values["gold_events"]

        actor_correct += result["actor_identity"]["correct"]
        actor_count += result["actor_identity"]["comparable_matches"]
        localization = result["localization"]
        if localization["matched_events_with_sequence"]:
            count = localization["matched_events_with_sequence"]
            seq_error_sum += localization["mean_absolute_sequence_error"] * count
            seq_error_count += count
        if localization["matched_events_with_timestamps"]:
            count = localization["matched_events_with_timestamps"]
            time_error_sum += localization["mean_absolute_time_error_seconds"] * count
            time_error_count += count

    return {
        "schema_version": "1.0",
        "meeting_count": len(per_meeting),
        "sequence_tolerance": seq_tolerance,
        "overall": _metrics(tp_total, pred_total, gold_total),
        "by_event_type": {
            event_type: _metrics(
                values["tp"], values["predicted"], values["gold"]
            )
            for event_type, values in sorted(counts_by_type.items())
        },
        "actor_identity": {
            "comparable_matches": actor_count,
            "correct": actor_correct,
            "accuracy": round(actor_correct / actor_count, 4) if actor_count else None,
        },
        "localization": {
            "matched_events_with_sequence": seq_error_count,
            "mean_absolute_sequence_error": (
                round(seq_error_sum / seq_error_count, 4)
                if seq_error_count else None
            ),
            "matched_events_with_timestamps": time_error_count,
            "mean_absolute_time_error_seconds": (
                round(time_error_sum / time_error_count, 4)
                if time_error_count else None
            ),
        },
        "per_meeting": per_meeting,
        "interpretation": (
            "Metrics compare analyzer-generated event labels with human annotations. "
            "They do not measure decision quality, consensus, or participant intent."
        ),
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")
            records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Synnoia decision events against human annotations."
    )
    parser.add_argument("dataset", help="JSONL file with predictions and gold annotations.")
    parser.add_argument(
        "--seq-tolerance",
        type=int,
        default=0,
        help="Maximum transcript-turn difference allowed for a match (default: 0).",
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
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
