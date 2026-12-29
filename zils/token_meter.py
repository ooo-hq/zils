"""Logical input accounting per question pass."""

import json

from .decisions import DecisionError


def billable_tokens(body, tokenizer):
    """Tokenize each question's canonical JSON input with the release's tokenizer.

    Call after request validation. Each question executes a full non-causal
    forward pass over the shared state and that question, so each question is
    metered for ``{"state": state, "questions": {qid: question}}``. Single-question
    requests match the single-object count exactly; model routing, prompt
    templates, and generated text remain excluded.
    """
    questions = body["questions"]
    if not isinstance(questions, dict) or not questions:
        raise DecisionError(422, "invalid_request", "Request must include at least one question.")
    state = body["state"]
    total = 0
    for qid, question in questions.items():
        text = json.dumps(
            {"state": state, "questions": {qid: question}},
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(ids, list) or not ids or not all(type(i) is int and i >= 0 for i in ids):
            raise DecisionError(503, "tokenizer_error", "Model tokenizer is unavailable.")
        total += len(ids)
    return total
