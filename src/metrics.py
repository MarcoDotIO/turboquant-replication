#!/usr/bin/env python3
"""NLP scoring functions for LongBench evaluation.

Provides token-level F1 (QA), ROUGE-L (summarization), and exact-match
(classification) metrics, plus a routing function that selects the correct
metric for each LongBench task.
"""

from __future__ import annotations

import re
import string
from typing import List

from rouge_score import rouge_scorer

# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Lowercase, strip articles, punctuation, and collapse whitespace."""
    text = text.lower()
    text = _ARTICLES_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------

def qa_f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score for QA tasks.

    Both strings are normalised (lowercase, remove articles / punctuation /
    extra whitespace) and then split into tokens.  Precision, recall, and F1
    are computed on the resulting token bags.

    Parameters
    ----------
    prediction : str
        Model-generated answer.
    ground_truth : str
        Reference answer.

    Returns
    -------
    float
        F1 score in [0, 1].
    """
    pred_tokens = _normalize(prediction).split()
    gt_tokens = _normalize(ground_truth).split()

    if not gt_tokens:
        return float(not pred_tokens)  # 1.0 if both empty, 0.0 otherwise
    if not pred_tokens:
        return 0.0

    common = sum(min(pred_tokens.count(tok), gt_tokens.count(tok))
                 for tok in set(gt_tokens))

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)
    f1 = 2.0 * precision * recall / (precision + recall)
    return f1


# Singleton scorer to avoid repeated initialisation.
_ROUGE_SCORER: rouge_scorer.RougeScorer | None = None


def _get_rouge_scorer() -> rouge_scorer.RougeScorer:
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        _ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _ROUGE_SCORER


def rouge_l_score(prediction: str, ground_truth: str) -> float:
    """ROUGE-L F-measure for summarisation tasks.

    Uses the ``rouge-score`` library with stemming enabled.

    Parameters
    ----------
    prediction : str
        Model-generated summary.
    ground_truth : str
        Reference summary.

    Returns
    -------
    float
        ROUGE-L F-measure in [0, 1].
    """
    if not prediction.strip() or not ground_truth.strip():
        return 0.0
    scorer = _get_rouge_scorer()
    scores = scorer.score(ground_truth, prediction)
    return scores["rougeL"].fmeasure


def classification_score(prediction: str, ground_truth: str) -> float:
    """Exact-match score for classification tasks.

    After normalisation, returns 1.0 if the normalised ground truth is
    contained in the normalised prediction, else 0.0.  This is tolerant of
    models that produce a short preamble before the label.

    Parameters
    ----------
    prediction : str
        Model output.
    ground_truth : str
        Expected label.

    Returns
    -------
    float
        1.0 or 0.0.
    """
    norm_pred = _normalize(prediction)
    norm_gt = _normalize(ground_truth)
    if not norm_gt:
        return 1.0 if not norm_pred else 0.0
    return 1.0 if norm_gt in norm_pred else 0.0


# ---------------------------------------------------------------------------
# Task-aware routing
# ---------------------------------------------------------------------------

# Mapping from LongBench task name to the metric function to use.
_QA_TASKS = frozenset({
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
})

_SUMMARIZATION_TASKS = frozenset({
    "gov_report",
    "multi_news",
})

_CLASSIFICATION_TASKS = frozenset({
    "trec",
})


def compute_score(
    prediction: str,
    ground_truths: List[str],
    task_name: str,
) -> float:
    """Route to the appropriate metric and return the best score over all references.

    Parameters
    ----------
    prediction : str
        Model-generated text.
    ground_truths : list[str]
        One or more reference answers.
    task_name : str
        LongBench task identifier (e.g. ``"narrativeqa"``, ``"trec"``).

    Returns
    -------
    float
        Score in [0, 1], maximised over the reference answers.

    Raises
    ------
    ValueError
        If *task_name* is not recognised.
    """
    if not ground_truths:
        return 0.0

    if task_name in _QA_TASKS:
        metric_fn = qa_f1_score
    elif task_name in _SUMMARIZATION_TASKS:
        metric_fn = rouge_l_score
    elif task_name in _CLASSIFICATION_TASKS:
        metric_fn = classification_score
    else:
        raise ValueError(
            f"Unknown task '{task_name}'. Expected one of: "
            f"{sorted(_QA_TASKS | _SUMMARIZATION_TASKS | _CLASSIFICATION_TASKS)}"
        )

    return max(metric_fn(prediction, gt) for gt in ground_truths)
