# Decision-event annotation and evaluation protocol

This protocol is for evaluating Synnoia's decision-event extraction against human annotations. It is not a decision-quality or consensus score.

## 1. Unit of annotation

Annotate an event at the transcript turn where the event first becomes explicit. One turn may contain multiple event types. Use the meeting's stable speaker IDs, not speaker names, when annotator identity is known.

Record the event type, turn sequence, optional audio-relative timestamp, and optional speaker ID. Preserve the source transcript and diarization output used for every annotation.

## 2. Event definitions

- `idea_proposed`: a participant introduces a distinct actionable proposal or candidate idea.
- `idea_supported`: a participant explicitly endorses an already identified idea. Record the first clear support event for that speaker/idea pair; repeated generic agreement should not be duplicated.
- `idea_refined`: a participant adds a substantive constraint, detail, or modification to an existing idea. Do not label simple repetition as refinement.
- `idea_adopted`: explicit verbal adoption or commitment to an idea. Do not infer adoption merely because discussion stops or nobody objects.
- `idea_compromised`: an explicit negotiated compromise between alternatives or positions.
- `conflict_detected`: explicit incompatible positions, objections, or disagreement concerning an idea or decision.
- `idea_status_changed`: a manually recorded application status change. Annotate only when the audit record for that manual action is available; do not infer it from a transcript.
- `conflict_status_changed`: a manually recorded conflict-state change. Annotate only from the application audit record.

For ambiguous speech, use the dataset's adjudication process rather than forcing a positive label. Keep the original wording and a brief rationale in the annotation workspace, even though the evaluator consumes only the event fields.

## 3. Recommended annotation workflow

1. Prepare a transcript with stable turn numbers, speaker IDs, and audio timestamps. Correct diarization before labeling events.
2. Have two annotators independently label the same pilot meetings without seeing Synnoia's predictions.
3. Compare disagreements and refine the codebook before annotating the full evaluation set.
4. Adjudicate disagreements with a third reviewer or a documented consensus process. Preserve both original annotations and the adjudicated reference.
5. Split meetings—not individual turns—into development and held-out test sets. Do not tune thresholds on the held-out set.
6. Report the number of meetings, turns, gold events per class, class imbalance, missing/uncertain annotations, and annotation agreement alongside model metrics.

Do not treat repeated turns from one meeting as independent samples when computing uncertainty intervals. For publication-quality results, use meeting-level resampling or another cluster-aware method.

## 4. JSONL dataset format

One JSON object per line:

```json
{
  "meeting_id": "pilot-001",
  "predicted_events": [
    {
      "id": "D1",
      "event_type": "idea_proposed",
      "seq": 2,
      "timestamp_s": 4.6,
      "actor_speaker_id": "S1"
    }
  ],
  "gold_events": [
    {
      "id": "G1",
      "event_type": "idea_proposed",
      "seq": 2,
      "timestamp_s": 4.7,
      "actor_speaker_id": "S1"
    }
  ]
}
```

The example above is illustrative only; it is not measured or gold-labeled research data. You may provide `meeting_state.decision_events` instead of `predicted_events` when using a Synnoia meeting JSON export:

```json
{
  "meeting_id": "pilot-001",
  "meeting_state": {
    "decision_events": []
  },
  "gold_events": []
}
```

Each event requires `event_type` and a non-negative integer `seq`. Optional fields are `id`, `timestamp_s`, `actor_speaker_id`, `idea_id`, and `conflict_id`. When both the prediction and annotation provide the same target field, it must match as well; this avoids matching two same-type events about different ideas or conflicts on one turn. Speaker IDs and target IDs in predictions and gold annotations must refer to the same meeting-level mapping.

## 5. Matching and metrics

The evaluator matches events only when their event types agree and their transcript sequence difference is within the configured tolerance. Matching is one-to-one, so a single gold annotation cannot satisfy duplicate predictions.

Report:
- Micro precision, recall, and F1 overall and per event type.
- False positives and false negatives per type.
- Actor-ID accuracy on matched events whose gold annotation includes an actor.
- Mean absolute sequence error and timestamp error on matched events with the relevant values.

The default sequence tolerance is zero. A non-zero tolerance should be justified and reported; run sensitivity comparisons rather than selecting a tolerance only because it improves a test score. Actor identity and localization are secondary metrics and do not change event-detection TP/FP/FN counts.

The evaluator does not infer historical labels from current idea/conflict statuses. It also does not claim that event extraction measures consensus, decision quality, fairness, or participant intent.
