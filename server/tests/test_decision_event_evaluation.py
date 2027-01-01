"""Tests for decision-event evaluation against human annotations."""

import json

import pytest

from app.evaluation.decision_events import (
    evaluate_dataset,
    evaluate_meeting,
    load_jsonl,
    main,
)


def event(event_type, seq, *, actor="S1", timestamp=0.0, event_id=None):
    return {
        "id": event_id,
        "event_type": event_type,
        "seq": seq,
        "timestamp_s": timestamp,
        "actor_speaker_id": actor,
    }


def test_exact_match_reports_precision_recall_f1_and_actor_accuracy():
    predicted = [
        event("idea_proposed", 1, actor="S1", timestamp=2.0, event_id="D1"),
        event("idea_supported", 3, actor="S2", timestamp=7.0, event_id="D2"),
    ]
    gold = [
        event("idea_proposed", 1, actor="S1", timestamp=2.2, event_id="G1"),
        event("idea_supported", 3, actor="S2", timestamp=7.5, event_id="G2"),
    ]

    result = evaluate_meeting(predicted, gold)

    assert result["metrics"]["true_positives"] == 2
    assert result["metrics"]["false_positives"] == 0
    assert result["metrics"]["false_negatives"] == 0
    assert result["metrics"]["precision"] == 1.0
    assert result["metrics"]["recall"] == 1.0
    assert result["metrics"]["f1"] == 1.0
    assert result["actor_identity"]["accuracy"] == 1.0
    assert result["localization"]["mean_absolute_time_error_seconds"] == 0.35


def test_sequence_tolerance_matches_nearby_turns_and_reports_error():
    predicted = [event("idea_proposed", 5, timestamp=10.0)]
    gold = [event("idea_proposed", 6, timestamp=10.4)]

    exact = evaluate_meeting(predicted, gold)
    tolerant = evaluate_meeting(predicted, gold, seq_tolerance=1)

    assert exact["metrics"]["true_positives"] == 0
    assert tolerant["metrics"]["true_positives"] == 1
    assert tolerant["localization"]["mean_absolute_sequence_error"] == 1.0
    assert tolerant["localization"]["mean_absolute_time_error_seconds"] == 0.4


def test_matching_is_one_to_one_and_does_not_overcount_duplicates():
    predicted = [
        event("idea_supported", 4, actor="S1", event_id="D1"),
        event("idea_supported", 4, actor="S2", event_id="D2"),
    ]
    gold = [event("idea_supported", 4, actor="S1", event_id="G1")]

    result = evaluate_meeting(predicted, gold)

    assert result["metrics"]["true_positives"] == 1
    assert result["metrics"]["false_positives"] == 1
    assert result["metrics"]["false_negatives"] == 0
    assert len(result["matches"]) == 1


def test_event_types_are_matched_exactly():
    predicted = [event("idea_adopted", 8)]
    gold = [event("idea_compromised", 8)]

    result = evaluate_meeting(predicted, gold)

    assert result["metrics"]["true_positives"] == 0
    assert result["metrics"]["false_positives"] == 1
    assert result["metrics"]["false_negatives"] == 1


def test_same_turn_events_for_different_ideas_do_not_match():
    predicted = [
        {
            **event("idea_supported", 4),
            "idea_id": "I-1",
        }
    ]
    gold = [
        {
            **event("idea_supported", 4),
            "idea_id": "I-2",
        }
    ]

    result = evaluate_meeting(predicted, gold)

    assert result["metrics"]["true_positives"] == 0
    assert result["metrics"]["false_positives"] == 1
    assert result["metrics"]["false_negatives"] == 1


def test_dataset_aggregates_meetings_and_accepts_exported_meeting_state():
    records = [
        {
            "meeting_id": "meeting-a",
            "predicted_events": [event("idea_proposed", 1)],
            "gold_events": [event("idea_proposed", 1)],
        },
        {
            "meeting_id": "meeting-b",
            "meeting_state": {
                "decision_events": [event("conflict_detected", 5)],
            },
            "gold_events": [event("conflict_detected", 5)],
        },
    ]

    result = evaluate_dataset(records)

    assert result["meeting_count"] == 2
    assert result["overall"]["true_positives"] == 2
    assert result["overall"]["f1"] == 1.0
    assert result["by_event_type"]["idea_proposed"]["f1"] == 1.0
    assert result["by_event_type"]["conflict_detected"]["f1"] == 1.0
    assert len(result["per_meeting"]) == 2


def test_invalid_events_and_tolerances_are_rejected():
    with pytest.raises(ValueError, match="event_type"):
        evaluate_meeting([event("unknown", 1)], [])

    with pytest.raises(ValueError, match="event_type"):
        evaluate_meeting([event([], 1)], [])

    with pytest.raises(ValueError, match="non-negative integer"):
        evaluate_meeting([event("idea_proposed", -1)], [])

    with pytest.raises(ValueError, match="seq_tolerance"):
        evaluate_meeting([], [], seq_tolerance=-1)


def test_zero_predictions_against_gold_events_produces_zero_f1():
    result = evaluate_meeting(
        [],
        [event("idea_proposed", 1)],
    )

    assert result["metrics"]["precision"] is None
    assert result["metrics"]["recall"] == 0.0
    assert result["metrics"]["f1"] == 0.0


def test_empty_dataset_is_valid_and_reports_undefined_metrics():
    result = evaluate_dataset([])

    assert result["meeting_count"] == 0
    assert result["overall"]["precision"] is None
    assert result["overall"]["recall"] is None
    assert result["overall"]["f1"] is None


def test_dataset_rejects_negative_tolerance_even_when_empty():
    with pytest.raises(ValueError, match="seq_tolerance"):
        evaluate_dataset([], seq_tolerance=-1)


def test_jsonl_loader_and_cli_write_report(tmp_path, capsys):
    dataset_path = tmp_path / "annotations.jsonl"
    output_path = tmp_path / "report.json"
    record = {
        "meeting_id": "meeting-cli",
        "predicted_events": [event("idea_proposed", 1)],
        "gold_events": [event("idea_proposed", 1)],
    }
    dataset_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    records = load_jsonl(dataset_path)
    assert len(records) == 1

    exit_code = main([
        str(dataset_path),
        "--output",
        str(output_path),
    ])

    captured = capsys.readouterr()
    written = json.loads(output_path.read_text(encoding="utf-8"))
    printed = json.loads(captured.out)
    assert exit_code == 0
    assert written["overall"]["f1"] == 1.0
    assert printed["overall"]["f1"] == 1.0


def test_jsonl_loader_reports_invalid_json_with_line_number(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_jsonl(path)
