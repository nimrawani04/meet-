"""Tests for optional sentence-embedding similarity and matcher integration."""

from app.analyzer import rules
from app.analyzer.embeddings import SemanticEmbeddingEngine
from app.models import Idea, MeetingState


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, text, **_kwargs):
        self.calls.append(text)
        vectors = {
            "add a backup server": [1.0, 0.0],
            "keep a failover server": [0.8, 0.6],
            "redesign the landing page": [0.0, 1.0],
        }
        return vectors[text]


def test_embedding_similarity_and_cache():
    model = FakeEncoder()
    engine = SemanticEmbeddingEngine(model=model, cache_size=4)

    score = engine.similarity("Add a backup server", "Keep a failover server")
    assert score is not None
    assert abs(score - 0.8) < 1e-6

    # Normalised text keys share cache entries across casing/whitespace changes.
    again = engine.similarity(" ADD A BACKUP SERVER ", "keep a failover server")
    assert again == score
    assert model.calls == ["add a backup server", "keep a failover server"]


def test_embedding_similarity_distinguishes_unrelated_text():
    engine = SemanticEmbeddingEngine(model=FakeEncoder())
    score = engine.similarity("Add a backup server", "Redesign the landing page")
    assert score is not None
    assert abs(score) < 1e-6


def test_embedding_engine_handles_empty_text():
    engine = SemanticEmbeddingEngine(model=FakeEncoder())
    assert engine.similarity("", "Add a backup server") is None


def test_semantic_match_can_link_ideas_without_shared_keywords(monkeypatch):
    state = MeetingState(
        id="semantic-test",
        title="Semantic matching",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    idea = Idea(
        id="I1",
        title="Backup server",
        summary="Add a backup server to improve uptime.",
        originator_id="S1",
        first_seq=1,
        first_timestamp_s=0.0,
        topic_id="T1",
        keywords=["backup", "server", "uptime"],
    )
    state.ideas.append(idea)

    # Stub the model boundary: this test verifies rule integration, not model quality.
    monkeypatch.setattr(rules, "semantic_similarity", lambda _a, _b: 0.76)
    related = rules._find_related_idea(
        kws=["resilience", "failover"],
        state=state,
        topic_id="T1",
        text="We should add a failover machine for resilience.",
    )
    assert related is idea


def test_keyword_matching_remains_available_without_embeddings(monkeypatch):
    state = MeetingState(
        id="keyword-fallback",
        title="Keyword fallback",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    idea = Idea(
        id="I1",
        title="Backup server",
        summary="Add a backup server to improve uptime.",
        originator_id="S1",
        first_seq=1,
        first_timestamp_s=0.0,
        topic_id="T1",
        keywords=["backup", "server", "uptime"],
    )
    state.ideas.append(idea)

    monkeypatch.setattr(rules, "semantic_similarity", lambda _a, _b: None)
    related = rules._find_related_idea(
        kws=["backup"],
        state=state,
        topic_id="T1",
        text="Add a backup.",
    )
    assert related is idea
