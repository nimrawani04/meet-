"""Evidence-linked review cues for potentially premature meeting convergence.

These deterministic heuristics are intended to prompt human review, not to infer
coercion, consensus quality, participant intent, or a causal decision outcome.
"""

from __future__ import annotations

from typing import Any

from ..models import MeetingState


def analyze_decision_reviews(state: MeetingState) -> dict[str, Any]:
    """Return review cues for adopted ideas using only recorded meeting evidence."""
    reviews: list[dict[str, Any]] = []

    utterances_by_idea: dict[str, list[Any]] = {}
    for utterance in state.utterances:
        for idea_id in utterance.idea_ids:
            utterances_by_idea.setdefault(idea_id, []).append(utterance)

    for idea in state.ideas:
        if idea.status not in {"adopted", "compromise"}:
            continue

        related_turns = sorted(
            utterances_by_idea.get(idea.id, []),
            key=lambda item: item.seq,
        )
        adoption_turns = [
            item for item in related_turns if "Adoption" in item.tags
        ]
        adoption_turn = adoption_turns[0] if adoption_turns else None
        analysis_end_seq = adoption_turn.seq if adoption_turn else (
            max((item.seq for item in state.utterances), default=0)
        )

        topic_turns = [
            item for item in state.utterances
            if item.topic_id == idea.topic_id and item.seq <= analysis_end_seq
        ]
        topic_speaker_ids = {item.speaker_id for item in topic_turns}
        active_speaker_ids = {
            speaker.id for speaker in state.speakers
            if speaker.first_seq is not None and speaker.first_seq <= analysis_end_seq
        }
        expected_participants = len(active_speaker_ids)
        observed_participants = len(topic_speaker_ids)
        coverage = (
            observed_participants / expected_participants
            if expected_participants else 0.0
        )

        # Count supporters only when a corresponding turn is present by the
        # observed adoption point. This avoids using later aggregate IDs.
        support_turns = [
            item for item in related_turns
            if item.seq <= analysis_end_seq
            and item.speaker_id != idea.originator_id
            and ("Agreement" in item.tags or "Builds On" in item.tags or "Adoption" in item.tags)
        ]
        supporting_speakers = sorted({item.speaker_id for item in support_turns})

        # Current open conflicts are reported as current-state evidence. Their
        # presence at the original adoption point cannot be reconstructed unless
        # an event log records when the conflict was opened/resolved.
        open_conflicts = [
            conflict for conflict in state.conflicts
            if conflict.status == "open"
            and idea.id in {conflict.idea_a_id, conflict.idea_b_id}
        ]

        signals: list[dict[str, Any]] = []
        evidence_seqs: set[int] = set()

        if adoption_turn:
            evidence_seqs.add(adoption_turn.seq)
            proposal_position = next(
                (index for index, item in enumerate(topic_turns) if item.seq == idea.first_seq),
                None,
            )
            adoption_position = next(
                (index for index, item in enumerate(topic_turns) if item.id == adoption_turn.id),
                None,
            )
            turns_to_adoption = (
                max(0, adoption_position - proposal_position - 1)
                if proposal_position is not None and adoption_position is not None
                else None
            )
            if turns_to_adoption is not None and turns_to_adoption <= 2:
                signals.append({
                    "code": "rapid_adoption",
                    "label": "Adopted after limited discussion",
                    "description": (
                        f"The idea was adopted within {turns_to_adoption} intervening "
                        "topic turn(s) after its proposal."
                    ),
                    "evidence_seqs": [idea.first_seq, adoption_turn.seq],
                })
        else:
            turns_to_adoption = None
            signals.append({
                "code": "adoption_event_unavailable",
                "label": "Adoption timing unavailable",
                "description": (
                    "The idea is currently marked adopted/compromise, but no turn "
                    "records an explicit adoption event. Timing-based review is unavailable."
                ),
                "evidence_seqs": [],
            })

        if expected_participants >= 3 and coverage < 0.5:
            participation_evidence = [item.seq for item in topic_turns]
            signals.append({
                "code": "limited_participation",
                "label": "Limited participant coverage",
                "description": (
                    f"{observed_participants} of {expected_participants} participants "
                    f"spoke on this topic by the analysis point ({coverage:.0%} coverage)."
                ),
                "evidence_seqs": participation_evidence,
            })

        if expected_participants >= 3 and len(supporting_speakers) <= 1:
            signals.append({
                "code": "concentrated_support",
                "label": "Support came from few distinct voices",
                "description": (
                    f"{len(supporting_speakers)} non-originating speaker(s) are recorded "
                    "as explicitly supporting, building on, or adopting this idea."
                ),
                "evidence_seqs": [item.seq for item in support_turns],
            })

        if open_conflicts:
            conflict_seqs = sorted({item.seq for item in open_conflicts})
            evidence_seqs.update(conflict_seqs)
            signals.append({
                "code": "open_conflict",
                "label": "Related disagreement remains open",
                "description": (
                    f"{len(open_conflicts)} linked conflict(s) are marked open "
                    "in the current meeting state. This does not establish whether "
                    "they were unresolved at the original adoption point."
                ),
                "evidence_seqs": conflict_seqs,
            })

        signal_codes = {item["code"] for item in signals}
        if "adoption_event_unavailable" in signal_codes and len(signal_codes) == 1:
            priority = "insufficient_evidence"
        elif "open_conflict" in signal_codes and len(signal_codes) >= 2:
            priority = "high"
        elif len(signal_codes) >= 2:
            priority = "medium"
        elif signals:
            priority = "low"
        else:
            priority = "no_flags"

        reviews.append({
            "idea_id": idea.id,
            "idea_title": idea.title,
            "idea_status": idea.status,
            "originator_id": idea.originator_id,
            "topic_id": idea.topic_id,
            "proposal_seq": idea.first_seq,
            "adoption_seq": adoption_turn.seq if adoption_turn else None,
            "adoption_event_found": adoption_turn is not None,
            "turns_to_adoption": turns_to_adoption,
            "participant_coverage": {
                "observed": observed_participants,
                "expected": expected_participants,
                "ratio": round(coverage, 3),
            },
            "distinct_supporting_speakers": len(supporting_speakers),
            "open_linked_conflicts": len(open_conflicts),
            "review_priority": priority,
            "signals": signals,
            "evidence_seqs": sorted(evidence_seqs | {
                seq for signal in signals for seq in signal["evidence_seqs"]
            }),
            "interpretation_note": (
                "Heuristic review cues only. These signals are not a probability, "
                "proof of premature consensus, or assessment of participant intent. "
                "Missing disagreement in the transcript is not proof of agreement."
            ),
        })

    return {
        "meeting_id": state.id,
        "review_method": "transparent_rule_based_v1",
        "review_count": len(reviews),
        "reviews": reviews,
    }
