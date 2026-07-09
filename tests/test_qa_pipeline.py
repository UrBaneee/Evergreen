"""DEV_SPEC Phase 3 hard-constraint unit tests: 100% of answers either carry a citation or
explicitly refuse — zero "answer body with no citation." Uses a fake client/adapter, no real API
calls — this constraint has to hold under any LLM output, including the model not cooperating,
inventing a doc_id that doesn't exist, or confidence coming out below τ_low while the model still
forces through some answer text. All of these "the model might misbehave" cases are backstopped
by code, not by asking nicely in the prompt.
"""

import json

from src.qa.confidence import Tier
from src.qa.pipeline import answer_question
from src.retrieval.adapter import RetrievedItem


class FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class FakeUsage:
    input_tokens = 10
    output_tokens = 10
    cache_creation_input_tokens = 0


class FakeResponse:
    def __init__(self, payload: dict):
        self.content = [FakeTextBlock(json.dumps(payload))]
        self.usage = FakeUsage()


class FakeMessages:
    def __init__(self, payload: dict):
        self.payload = payload

    def create(self, **kwargs):
        return FakeResponse(self.payload)


class FakeClient:
    def __init__(self, payload: dict):
        self.messages = FakeMessages(payload)


class FakeAdapter:
    def __init__(self, items: list[RetrievedItem]):
        self._items = items

    def retrieve_with_metadata(self, query, k=5, **kwargs):
        return self._items[:k]


def active_item(item_id="w01", score=0.8):
    return RetrievedItem(item_id=item_id, content="deploy policy text", source_ref=item_id,
                          source_type="wiki", owner="maya", domain_tags=["deployment"],
                          status="active", valid_until=None, score=score)


def stale_item(item_id="w02", score=0.7):
    return RetrievedItem(item_id=item_id, content="rate limit text", source_ref=item_id,
                          source_type="wiki", owner="devon", domain_tags=["api"],
                          status="stale", valid_until=None, score=score)


def test_model_says_refused_yields_empty_answer_and_no_citations():
    client = FakeClient({"refused": True, "answer": "", "citations": [], "self_assessment": 20})
    result, _ = answer_question(client, FakeAdapter([active_item()]), "some question")
    assert result.refused is True
    assert result.answer == ""
    assert result.cited_item_ids == []
    assert result.tier == Tier.LOW


def test_model_answers_but_cites_only_hallucinated_ids_forces_refusal():
    """The model invents an id that isn't in the retrieval results — it must be filtered out, and
    if nothing genuine remains after filtering, refusal must be forced."""
    client = FakeClient({
        "refused": False, "answer": "Here is a confident-sounding answer.",
        "citations": [{"item_id": "does-not-exist", "support_score": 95}],
        "self_assessment": 90,
    })
    result, _ = answer_question(client, FakeAdapter([active_item()]), "some question")
    assert result.refused is True
    assert result.answer == ""
    assert result.cited_item_ids == []


def test_low_confidence_with_real_citations_still_suppresses_answer_text():
    """The model gives a genuine citation and some answer text, but support/self-assessment are
    both low, so the computed confidence lands in LOW — the answer text must be suppressed; a
    genuine citation doesn't earn it a pass."""
    client = FakeClient({
        "refused": False, "answer": "A low-confidence answer that should not surface.",
        "citations": [{"item_id": "w01", "support_score": 5}],
        "self_assessment": 5,
    })
    result, _ = answer_question(
        client, FakeAdapter([active_item(score=0.05)]), "some question",
        tau_high=0.6, tau_low=0.35,
    )
    assert result.tier == Tier.LOW
    assert result.refused is True
    assert result.answer == ""
    assert result.cited_item_ids == []


def test_high_confidence_with_valid_citation_surfaces_answer():
    client = FakeClient({
        "refused": False, "answer": "A well-grounded answer.",
        "citations": [{"item_id": "w01", "support_score": 95}],
        "self_assessment": 90,
    })
    result, _ = answer_question(
        client, FakeAdapter([active_item(score=0.9)]), "some question",
        tau_high=0.6, tau_low=0.35,
    )
    assert result.tier == Tier.HIGH
    assert result.refused is False
    assert result.answer == "A well-grounded answer."
    assert result.cited_item_ids == ["w01"]


def test_stale_citation_caps_tier_at_medium_even_with_high_confidence_inputs():
    client = FakeClient({
        "refused": False, "answer": "Confidently repeats a stale fact.",
        "citations": [{"item_id": "w02", "support_score": 95}],
        "self_assessment": 95,
    })
    result, _ = answer_question(
        client, FakeAdapter([stale_item(score=0.9)]), "some question",
        tau_high=0.6, tau_low=0.35,
    )
    assert result.tier == Tier.MEDIUM  # hard-capped, never HIGH
    assert result.refused is False     # MEDIUM still shows the answer (with a warning), it isn't a refusal
    assert result.cited_item_ids == ["w02"]


def test_every_result_either_has_citations_or_is_refused():
    """Exhaustively tries several output combinations, asserting the "zero answer body without a
    citation" hard constraint holds across every branch."""
    scenarios = [
        {"refused": True, "answer": "", "citations": [], "self_assessment": 10},
        {"refused": False, "answer": "x", "citations": [], "self_assessment": 50},
        {"refused": False, "answer": "x", "citations": [{"item_id": "ghost", "support_score": 80}], "self_assessment": 80},
        {"refused": False, "answer": "x", "citations": [{"item_id": "w01", "support_score": 10}], "self_assessment": 10},
        {"refused": False, "answer": "x", "citations": [{"item_id": "w01", "support_score": 90}], "self_assessment": 90},
    ]
    for payload in scenarios:
        client = FakeClient(payload)
        result, _ = answer_question(client, FakeAdapter([active_item(score=0.5)]), "q")
        assert (len(result.cited_item_ids) > 0) or result.refused, \
            f"violated hard constraint for payload={payload}: answer={result.answer!r} has no citations and isn't refused"
        if result.refused:
            assert result.answer == "" and result.cited_item_ids == []
