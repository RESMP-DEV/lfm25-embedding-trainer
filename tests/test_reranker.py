"""Tests for the reranker scoring, the pointwise loss, and the teacher term."""

from __future__ import annotations

import numpy as np
import pytest

from lfm25_embedding_trainer.reranker import (
    DEFAULT_INSTRUCTION,
    FALSE_TOKEN_ID,
    TRUE_TOKEN_ID,
    build_rerank_triples,
    format_rerank_input,
    pointwise_pair_loss,
    pointwise_triple_loss,
    yes_no_probability,
)
from lfm25_embedding_trainer.training import _distillation_loss, _teacher_kl_divergence


def test_yes_no_probability_matches_the_two_way_softmax() -> None:
    true_logits = np.array([2.0, -1.0, 0.5, 4.0])
    false_logits = np.array([0.0, 3.0, 0.5, -2.0])

    probabilities = yes_no_probability(true_logits, false_logits)

    stacked = np.stack([true_logits, false_logits], axis=-1)
    exponentials = np.exp(stacked)
    expected = exponentials[:, 0] / exponentials.sum(axis=1)
    assert np.allclose(probabilities, expected)


def test_yes_no_probability_follows_the_logit_gap() -> None:
    relevant = yes_no_probability(np.array(3.0), np.array(0.0))
    rejected = yes_no_probability(np.array(0.0), np.array(3.0))

    assert relevant > 0.5
    assert rejected < 0.5
    assert relevant == pytest.approx(1.0 - rejected)


def test_pointwise_pair_loss_is_the_cross_entropy_of_the_two_way_softmax() -> None:
    true_logits = np.array([2.0, -2.0])
    false_logits = np.array([0.0, 0.0])
    labels = np.array([1.0, 0.0])

    loss = pointwise_pair_loss(true_logits, false_logits, labels)

    expected = (
        np.log(1 / yes_no_probability(true_logits[0], false_logits[0]))
        + np.log(1 / (1 - yes_no_probability(true_logits[1], false_logits[1])))
    ) / 2
    assert loss == pytest.approx(expected)


def test_pointwise_triple_loss_matches_the_hand_computed_value() -> None:
    true_logits = np.array([3.0, 0.0, -2.0])
    false_logits = np.array([0.0, 1.0, 0.0])

    loss = pointwise_triple_loss(true_logits[0], false_logits[0], true_logits[1:], false_logits[1:])

    positive_loss = np.log1p(np.exp(false_logits[0] - true_logits[0]))
    negative_loss = np.mean(np.log1p(np.exp(true_logits[1:] - false_logits[1:])))
    assert loss == pytest.approx((positive_loss + negative_loss) / 2)


def test_pointwise_triple_loss_falls_when_the_positive_looks_more_relevant() -> None:
    confident = pointwise_triple_loss(
        np.array(5.0), np.array(0.0), np.array([0.0]), np.array([5.0])
    )
    unsure = pointwise_triple_loss(np.array(0.5), np.array(0.0), np.array([0.0]), np.array([5.0]))

    assert confident < unsure


def test_pointwise_triple_loss_needs_a_negative() -> None:
    with pytest.raises(ValueError, match="at least one negative"):
        pointwise_triple_loss(np.array(1.0), np.array(0.0), np.array([]), np.array([]))


def test_zero_teacher_weight_reproduces_the_original_objective() -> None:
    base_loss = 1.5
    student_rows = [np.array([2.0, 1.0, 0.0])]
    teacher_rows = [np.array([0.0, 2.0, 1.0])]

    unchanged = _distillation_loss(base_loss, student_rows, teacher_rows, teacher_kl_weight=0.0)

    assert unchanged is base_loss
    weighted = _distillation_loss(base_loss, student_rows, teacher_rows, teacher_kl_weight=0.5)
    assert weighted != base_loss


def test_teacher_divergence_is_zero_for_matching_distributions() -> None:
    rows = [np.array([1.0, 2.0, 3.0])]

    assert _teacher_kl_divergence(rows, rows) == pytest.approx(0.0, abs=1e-12)


def test_teacher_divergence_matches_the_hand_computed_value() -> None:
    student = np.array([1.0, 2.0, 3.0])
    teacher = np.array([3.0, 2.0, 1.0])

    divergence = _teacher_kl_divergence([student], [teacher])

    student_log = np.log(np.exp(student) / np.exp(student).sum())
    teacher_log = np.log(np.exp(teacher) / np.exp(teacher).sum())
    expected = float(np.sum(np.exp(teacher_log) * (teacher_log - student_log)))
    assert divergence == pytest.approx(expected)
    assert divergence > 0


def test_format_rerank_input_carries_instruction_query_and_document() -> None:
    formatted = format_rerank_input(DEFAULT_INSTRUCTION, "reset router", "hold the button")

    assert DEFAULT_INSTRUCTION in formatted
    assert "reset router" in formatted
    assert "hold the button" in formatted
    assert formatted.index(DEFAULT_INSTRUCTION) < formatted.index("reset router")
    assert formatted.index("reset router") < formatted.index("hold the button")


def test_build_rerank_triples_reads_the_negatives_field() -> None:
    rows = [
        {"query": "q1", "positive": "p1", "negatives": ["n1", "n2"]},
        {"query": "q2", "positive": "p2"},
    ]

    triples = build_rerank_triples(rows)

    assert triples[0].query == "q1"
    assert triples[0].positive == "p1"
    assert triples[0].negatives == ("n1", "n2")
    assert triples[1].negatives == ()


def test_build_rerank_triples_reads_mined_document_references() -> None:
    rows = [
        {
            "query": "q1",
            "positive": "p1",
            "negatives": [
                {"source": "manual", "source_id": "9", "text": "mined negative"},
            ],
        }
    ]

    assert build_rerank_triples(rows)[0].negatives == ("mined negative",)


def test_build_rerank_triples_caps_the_negatives() -> None:
    rows = [{"query": "q1", "positive": "p1", "negatives": ["n1", "n2", "n3"]}]

    assert build_rerank_triples(rows, max_negatives=2)[0].negatives == ("n1", "n2")


def test_reranker_token_ids_match_the_owned_teacher() -> None:
    assert (TRUE_TOKEN_ID, FALSE_TOKEN_ID) == (9693, 2152)


def test_negatives_join_the_embed_denominator() -> None:
    torch = pytest.importorskip("torch", exc_type=ImportError)
    from lfm25_embedding_trainer.training import _multi_positive_loss

    relevance = {"q1": {"d1"}}
    with_negative = _multi_positive_loss(
        torch.tensor([[2.0, 2.0, 0.0]]), ["q1"], ["d1", "d1", "negative-1"], relevance
    )
    without_negative = _multi_positive_loss(
        torch.tensor([[2.0, 2.0]]), ["q1"], ["d1", "d1"], relevance
    )

    assert with_negative > without_negative
