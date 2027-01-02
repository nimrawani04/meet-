"""Tests for human inter-annotator agreement evaluation."""

import json

import pytest

from app.evaluation.annotator_agreement import (
    evaluate_dataset,
    evaluate_meeting,
    main,
)


def event(event_type, seq, *, actor="S1", event_id=None):
    return {
        "id": event_id,
        "event_type": event_type,
        "seq": seq,
        "actor_speaker_id": actor,
    }


def record(a_events, b_events, *, meeting_id="meeting-1", turn_count=4, seq_origin=1):
    return {
        "meeting_id": meeting_id,
        "turn_count": turn_count,
        "seq_origin": seq_origin,
        "annotator_a_id": "A1",
        "annotator_b_id": "A2",
        "annotator_a_events": a_events,
        "annotator_b_events": b_events,
    }


def test_perfect_agreement_reports_event_f1_kappa_and_actor_agreement():
    result = evaluate_meeting(
        record(
            [event("idea_proposed", 1, actor="S1"), event("idea_adopted", 3, actor="S2")],
            [event("idea_proposed", 1, actor="S1"), event("idea_adopted", 3, actor="S2")],
        )
    )

    assert result["event_matching"]["metrics"]["f1"] == 1.0
    assert result["event_matching"]["by_event_type"]["idea_proposed"]["f1"] == 1.0
    assert result["turn_presence_agreement"]["by_event_type"]["idea_proposed"]["cohens_kappa"] == 1.0
    assert result["actor_identity_agreement"]["agreement"] == 1.0


def test_event_f1_and_exact_turn_kappa_are_reported_separately():
    result = evaluate_meeting(
        record(
            [event("idea_proposed", 2)],
            [event("idea_proposed", 3)],
        ),
        seq_tolerance=1,
    )

    assert result["event_matching"]["by_event_type"]["idea_proposed"]["true_positives"] == 1
    assert result["event_matching"]["metrics"]["f1"] == 1.0
    assert result["turn_presence_agreement"]["by_event_type"]["idea_proposed"]["cohens_kappa"] < 1.0


def test_duplicate_events_on_one_turn_are_counted_once_for_turn_kappa():
    result = evaluate_meeting(
        record(
            [
                event("idea_supported", 2, actor="S1"),
                event("idea_supported", 2, actor="S2"),
            ],
            [event("idea_supported", 2, actor="S1")],
        )
    )

    turn_result = result["turn_presence_agreement"]["by_event_type"]["idea_supported"]
    event_result = result["event_matching"]["by_event_type"]["idea_supported"]
    assert turn_result["annotator_a_positive_turns"] == 1
    assert turn_result["annotator_b_positive_turns"] == 1
    assert event_result["predicted_events"] == 2
    assert event_result["true_positives"] == 1


def test_turn_level_kappa_reports_both_positive_and_negative_turns():
    result = evaluate_meeting(
        record(
            [event("conflict_detected", 1)],
            [event("conflict_detected", 1), event("conflict_detected", 2)],
            turn_count=4,
        )
    )

    agreement = result["turn_presence_agreement"]["by_event_type"]["conflict_detected"]
    assert agreement["both_positive"] == 1
    assert agreement["annotator_b_only"] == 1
    assert agreement["both_negative"] == 2
    assert agreement["cohens_kappa"] == 0.5


def test_absent_class_has_perfect_observed_agreement_but_undefined_kappa():
    result = evaluate_meeting(record([], []))
    agreement = result["turn_presence_agreement"]["by_event_type"]["idea_refined"]

    assert agreement["observed_agreement"] == 1.0
    assert agreement["cohens_kappa"] is None


def test_zero_based_sequence_origin_is_supported():
    result = evaluate_meeting(
        record(
            [event("idea_proposed", 0)],
            [event("idea_proposed", 0)],
            turn_count=2,
            seq_origin=0,
        )
    )
    assert result["turn_presence_agreement"]["by_event_type"]["idea_proposed"]["sequence_range"] == [0, 1]


def test_invalid_turn_count_origin_and_event_sequence_are_rejected():
    with pytest.raises(ValueError, match="turn_count"):
        evaluate_meeting({**record([], []), "turn_count": -1})
    with pytest.raises(ValueError, match="seq_origin"):
        evaluate_meeting({**record([], []), "seq_origin": 2})
    with pytest.raises(ValueError, match="outside the transcript range"):
        evaluate_meeting(record([event("idea_proposed", 5)], []))


def test_two_distinct_annotator_ids_are_required():
    bad = record([], [])
    bad["annotator_b_id"] = bad["annotator_a_id"]
    with pytest.raises(ValueError, match="distinct annotators"):
        evaluate_meeting(bad)


def test_actor_agreement_ignores_missing_speaker_labels():
    result = evaluate_meeting(
        record(
            [event("idea_proposed", 1, actor=None)],
            [event("idea_proposed", 1, actor="S2")],
        )
    )

    assert result["actor_identity_agreement"]["comparable_matched_events"] == 0
    assert result["actor_identity_agreement"]["agreement"] is None


def test_dataset_pools_counts_across_meetings_without_turn_leakage():
    result = evaluate_dataset(
        [
            record(
                [event("idea_proposed", 1)],
                [event("idea_proposed", 1)],
                meeting_id="meeting-a",
            ),
            record(
                [event("idea_proposed", 2)],
                [],
                meeting_id="meeting-b",
            ),
        ]
    )

    pooled = result["event_matching"]["by_event_type"]["idea_proposed"]
    assert result["meeting_count"] == 2
    assert pooled["true_positives"] == 1
    assert pooled["false_positives"] == 1
    assert pooled["false_negatives"] == 0


def test_duplicate_meeting_ids_are_rejected():
    first = record([], [], meeting_id="same")
    second = record([], [], meeting_id="same")
    with pytest.raises(ValueError, match="Duplicate meeting_id"):
        evaluate_dataset([first, second])


def test_dataset_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="seq_tolerance"):
        evaluate_dataset([], seq_tolerance=-1)


def test_cli_writes_and_prints_agreement_report(tmp_path, capsys):
    path = tmp_path / "pairs.jsonl"
    output = tmp_path / "agreement.json"
    path.write_text(
        json.dumps(
            record(
                [event("idea_proposed", 1)],
                [event("idea_proposed", 1)],
            )
        ) + "\n",
        encoding="utf-8",
    )

    exit_code = main([str(path), "--output", str(output)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["event_matching"]["metrics"]["f1"] == 1.0
    assert json.loads(captured.out)["meeting_count"] == 1
