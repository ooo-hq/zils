"""Zils' TypeSafe-style wire contract, independent of model and storage libraries."""

import json
import math

MAX_BODY = 1024 * 1024
MAX_DEPTH = 32
MAX_BATCH_REQUESTS = 64
ROLES = ("user", "context", "answer")
ROLE_ORDER = {role: index for index, role in enumerate(ROLES)}
# vllm-sr/5.0 question fields whose semantics Zils does not execute; refuse rather than drop.
UNSUPPORTED_QUESTION_FIELDS = (
    "head",
    "decision_adapter",
    "over",
    "threshold",
    "at",
    "rate",
)


class DecisionError(Exception):
    def __init__(
        self,
        status,
        code,
        message,
        field=None,
        retry_after=None,
        *,
        question=None,
        state=None,
        reason=None,
        limit=None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.field = field
        self.retry_after = retry_after
        self.question = question
        self.state = state
        self.reason = reason
        self.limit = limit


def invalid(field=None):
    return DecisionError(422, "invalid_request", "Request field is missing or unsupported.", field)


def render(value):
    return (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )


def _tree(value, max_depth=MAX_DEPTH):
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > max_depth:
            raise invalid()
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise invalid()
            pending.extend((v, depth + 1) for v in item.values())
            pending.extend((k, depth + 1) for k in item)
        elif isinstance(item, list):
            pending.extend((v, depth + 1) for v in item)
        elif isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError:
                raise invalid() from None
        elif type(item) is float:
            if not math.isfinite(item):
                raise invalid()
        elif item is not None and type(item) not in (bool, int):
            raise invalid()


def decode_body(raw, limit=MAX_BODY, max_depth=MAX_DEPTH):
    if len(raw) > limit:
        raise DecisionError(413, "body_too_large", "Request exceeds the body limit.")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError("non-finite number")

    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=constant)
    except (UnicodeError, ValueError, RecursionError):
        raise DecisionError(
            400, "invalid_json", "Body must be valid UTF-8 JSON with unique keys."
        ) from None
    _tree(result, max_depth)
    return result


def _description(value, nullable=False):
    return isinstance(value, (str, dict, list)) or (nullable and value is None)


def _positive_number(value):
    """A positive finite JSON number as a float, or None (huge ints do not fit a float)."""
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _validate_options(options):
    if not isinstance(options, dict) or set(options) - {"deadline_ms", "return_meta", "max_tokens"}:
        raise invalid(["body", "options"])
    if "deadline_ms" in options and _positive_number(options["deadline_ms"]) is None:
        raise invalid(["body", "options", "deadline_ms"])
    if "return_meta" in options and type(options["return_meta"]) is not bool:
        raise invalid(["body", "options", "return_meta"])
    if "max_tokens" in options and (
        type(options["max_tokens"]) is not int or options["max_tokens"] < 1
    ):
        raise invalid(["body", "options", "max_tokens"])


def _apply_roles(state, roles):
    """Order dict state keys by semantic vllm-sr/5.0 roles (user, context, answer, other)."""
    if not isinstance(roles, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or v not in ROLE_ORDER
        for k, v in roles.items()
    ):
        raise invalid(["body", "roles"])
    if not isinstance(state, dict) or not roles:
        return state
    ordered = sorted(
        enumerate(state),
        key=lambda pair: (ROLE_ORDER.get(roles.get(pair[1]), len(ROLE_ORDER)), pair[0]),
    )
    return {key: state[key] for _, key in ordered}


def full_input_questions(body):
    """Question ids requesting vllm-sr/5.0 full-input coverage proof."""
    if not isinstance(body, dict) or not isinstance(body.get("questions"), dict):
        return frozenset()
    return frozenset(
        qid
        for qid, q in body["questions"].items()
        if isinstance(q, dict) and q.get("require_full_input") is True
    )


def request_deadline_ms(body):
    """Positive deadline_ms from vllm-sr/5.0 options, or None."""
    if not isinstance(body, dict) or not isinstance(body.get("options"), dict):
        return None
    return _positive_number(body["options"].get("deadline_ms"))


def validate_request(body):
    """The request with unknown keys dropped, as TypeSafe does; raises DecisionError."""
    _tree(body)
    if not isinstance(body, dict) or not {"state", "model", "questions"} <= set(body):
        raise invalid(["body"])
    if "assets" in body:  # TypeSafe's image field: refuse it rather than answer without the image
        raise invalid(["body", "assets"])
    if not _description(body["state"]):
        raise invalid(["body", "state"])
    if not isinstance(body["model"], str) or not 1 <= len(body["model"]) <= 128:
        raise invalid(["body", "model"])
    if "options" in body:
        _validate_options(body["options"])
    state = _apply_roles(body["state"], body["roles"]) if "roles" in body else body["state"]
    questions = body["questions"]
    if not isinstance(questions, dict) or not questions:
        raise invalid(["body", "questions"])
    for qid, q in questions.items():
        loc = ["body", "questions", qid]
        if not qid or not isinstance(q, dict):
            raise invalid(loc)
        for bad_key in UNSUPPORTED_QUESTION_FIELDS:
            if bad_key in q:
                raise invalid([*loc, bad_key])
        if "require_full_input" in q and type(q["require_full_input"]) is not bool:
            raise invalid([*loc, "require_full_input"])
        if "preset" in q and (not isinstance(q["preset"], str) or not q["preset"]):
            raise invalid([*loc, "preset"])
        if "overflow" in q:
            if q["overflow"] != "truncate" or q.get("require_full_input") is True:
                raise invalid([*loc, "overflow"])
        if not _description(q.get("instructions"), nullable=True):
            raise invalid([*loc, "instructions"])
        kind, criteria = q.get("type"), q.get("criteria")
        if kind == "noul":
            if criteria is not None and (
                not isinstance(criteria, dict)
                or set(criteria) - {"true", "false"}
                or not all(_description(v, True) for v in criteria.values())
            ):
                raise invalid([*loc, "criteria"])
        elif kind == "choice":
            if (
                not isinstance(criteria, dict)
                or not 1 <= len(criteria) <= 255
                or any(not k or not _description(v, True) for k, v in criteria.items())
            ):
                raise invalid([*loc, "criteria"])
        elif kind == "score":
            if (
                not isinstance(criteria, list)
                or not 1 <= len(criteria) <= 10
                or not all(_description(v) for v in criteria)
            ):
                raise invalid([*loc, "criteria"])
        else:
            raise invalid([*loc, "type"])
    try:
        size = len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (ValueError, RecursionError):
        raise invalid() from None
    if size > MAX_BODY:
        raise DecisionError(413, "body_too_large", "Request exceeds the body limit.")
    keep = ("type", "instructions", "criteria")
    return {
        "state": state,
        "model": body["model"],
        "questions": {qid: {k: q[k] for k in keep if k in q} for qid, q in questions.items()},
    }


def validate_batch_request(body):
    """Validate a vllm-sr/5.0 POST /v1/systemone/batch body; raises DecisionError."""
    _tree(body)
    if (
        not isinstance(body, dict)
        or not {"model", "requests"} <= set(body)
        or set(body) - {"model", "requests", "options"}
    ):
        raise invalid(["body"])
    model = body["model"]
    if not isinstance(model, str) or not 1 <= len(model) <= 128:
        raise invalid(["body", "model"])
    if "options" in body:
        _validate_options(body["options"])
    requests = body["requests"]
    if not isinstance(requests, dict) or not 1 <= len(requests) <= MAX_BATCH_REQUESTS:
        raise invalid(["body", "requests"])
    try:
        size = len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (ValueError, RecursionError):
        raise invalid() from None
    if size > MAX_BODY:
        raise DecisionError(413, "body_too_large", "Request exceeds the body limit.")
    validated = {}
    for name, item in requests.items():
        if not name or not isinstance(item, dict) or "options" in item:
            raise DecisionError(
                422,
                "invalid_request",
                "Request field is missing or unsupported.",
                ["body", "requests", name],
                state=name or None,
            )
        item_body = {**item, "model": item["model"] if "model" in item else model}
        try:
            validated[name] = validate_request(item_body)
        except DecisionError as error:
            field = (
                ["body", "requests", name, *error.field[1:]]
                if error.field and error.field[0] == "body"
                else ["body", "requests", name]
            )
            raise DecisionError(
                error.status,
                error.code,
                str(error),
                field,
                error.retry_after,
                question=error.question,
                state=name,
                reason=error.reason,
                limit=error.limit,
            ) from None
    return {"model": model, "requests": validated}


def fixed_predictions(body):
    """Predictions for questions with one option, which need no model: that option, certain."""
    return {
        qid: {"probabilities": {key: 1.0}, "input_tokens": 0}
        for qid, question in body["questions"].items()
        for keys in [list(option_descriptions(question))]
        if len(keys) == 1
        for key in keys
    }


def option_descriptions(question):
    kind = question["type"]
    criteria = question.get("criteria")
    if kind == "noul":
        return {
            k: render(
                (criteria or {}).get(k)
                if (criteria or {}).get(k) is not None
                else f"The proposition is {k}."
            )
            for k in ("true", "false")
        }
    if kind == "choice":
        return {k: render(v) if v is not None else k for k, v in criteria.items()}
    return {str(i): render(value) for i, value in enumerate(criteria)}


def make_response(release_id, body, predictions, *, full_input=()):
    bad = DecisionError(502, "invalid_model_response", "Model returned an invalid result.")
    if not isinstance(predictions, dict) or set(predictions) != set(body["questions"]):
        raise bad
    full_input = set(full_input)
    answers, tokens = {}, 0
    for qid, question in body["questions"].items():
        row = predictions[qid]
        keys = list(option_descriptions(question))
        if not isinstance(row, dict) or set(row) != {"probabilities", "input_tokens"}:
            raise bad
        probs = row["probabilities"]
        count = row["input_tokens"]
        if (
            not isinstance(probs, dict)
            or set(probs) != set(keys)
            or type(count) is not int
            or count < 0
        ):
            raise bad
        values = [probs[k] for k in keys]
        if any(
            type(p) not in (float, int) or not math.isfinite(p) or not 0 <= p <= 1 for p in values
        ):
            raise bad
        total = math.fsum(values)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise bad
        values = [float(p / total) for p in values]
        kind = question["type"]
        answer = {"type": kind}
        if kind == "noul":
            answer["noul"] = values[0]
        else:
            n = len(values)
            mode = values.index(max(values))
            answer["probabilities"] = dict(zip(keys, values, strict=True))
            if kind == "choice":
                answer["choice"] = keys[mode]
                confidence = 1.0 if n == 1 else (values[mode] - 1 / n) / (1 - 1 / n)
            else:
                answer["score"] = sum(i * p for i, p in enumerate(values))
                answer["legend"] = dict(enumerate(question["criteria"]))
                answer["legend"] = {str(k): v for k, v in answer["legend"].items()}
                spread = sum(p * abs(i - mode) for i, p in enumerate(values))
                uniform = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
                confidence = 1.0 if n == 1 else 1 - spread / uniform
            answer["confidence"] = max(0.0, min(1.0, confidence))
        if qid in full_input:
            answer["input_coverage"] = "complete"
        answers[qid] = answer
        tokens += count
    return {
        "model": release_id,
        "answers": answers,
        "usage": {"input_tokens": tokens, "output_tokens": 0},
    }
