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
  "turn_count": 12,
  "seq_origin": 1,
  "annotator_a_id": "annotator-1",
  "annotator_b_id": "annotator-2",
  "annotator_a_events": [
    {
      "event_type": "idea_proposed",
      "seq": 2,
      "timestamp_s": 4.6,
      "actor_speaker_id": "S1",
      "idea_id": "I1"
    }
  ],
  "annotator_b_events": [
    {
      "event_type": "idea_proposed",
      "seq": 2,
      "timestamp_s": 4.7,
      "actor_speaker_id": "S1",
      "idea_id": "I1"
    }
  ]
}
```

Each record represents two independent annotation passes over the same meeting transcript. The annotator IDs must be distinct. `turn_count` is the number of transcript turns. Synnoia uses one-based turn sequences; set `seq_origin` to `0` only for a zero-based transcript. Every event sequence must fall within the declared range. The event fields follow the decision-event evaluator's schema.

Never merge the two annotators' labels before measuring agreement. Do not expose Synnoia predictions to annotators during this reliability pass. Speaker IDs must use the same diarization mapping for both annotators.

## 5. Agreement metrics

The agreement tool reports two distinct measures:

- **One-to-one event matching:** event-type precision, recall, and F1 between annotator A and annotator B. A candidate pair must have the same event type, be within the configured sequence tolerance, and not conflict on an idea or conflict ID when both annotations provide that ID. A gold annotation can match at most one event.
- **Turn-presence agreement:** per-event-type observed agreement and Cohen's kappa over every transcript turn, including turns where both annotators did not assign that event type. This uses exact turn positions, even when a non-zero event-matching tolerance is configured.
- **Actor identity agreement:** the proportion of matched events with equal speaker IDs, among matches where both annotators supplied an actor.

The default event sequence tolerance is zero. Report any non-zero tolerance and interpret the turn-presence kappa separately. Event-level matching can distinguish multiple same-type events on a turn; binary turn-presence agreement intentionally treats them as one positive turn.

Cohen's kappa is `null` when expected agreement is 1 (for example, both annotators mark a class absent on every turn) or there are no turns. In those cases, report the positive counts and observed agreement; do not replace the undefined kappa with an invented value. Kappa can also be affected by class prevalence, so report raw agreement and event counts alongside it.

## 6. Run the tools

From the `server/` directory, compare two annotators:

```bash
python -m app.evaluation.annotator_agreement path/to/paired_annotations.jsonl --seq-tolerance 1 --output agreement_report.json
```

Then evaluate the adjudicated gold labels against Synnoia:

```bash
python -m app.evaluation.decision_events path/to/adjudicated_annotations.jsonl --output evaluation_report.json
```

The first report measures human-label consistency; the second measures analyzer event extraction against an adjudicated reference. Do not substitute one for the other.

## 7. Interpretation limits

The evaluator does not infer historical labels from current idea/conflict statuses. These annotation and evaluation tools do not establish consensus, decision quality, fairness, or participant intent. Validate the codebook on pilot meetings and document adjudication decisions before publication claims.
