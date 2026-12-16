"""Reads the judge's JSON answer."""
import json

FIELDS = {
    "full": {
        "rationale": str,
        "spans": list,
        "is_hallucinated": bool,
        "hallucination_probability": (int, float),
    },
    "verdict": {"is_hallucinated": bool},
}


class InvalidAnswer(ValueError):
    pass


def parse_answer(text: str, variant: str) -> tuple[dict, bool]:
    """Returns the answer and whether the text was nothing but JSON."""
    try:
        answer, strict = json.loads(text), True
    except json.JSONDecodeError as error:
        answer, strict = json_inside(text, error), False

    if not isinstance(answer, dict):
        raise InvalidAnswer("not a JSON object")
    for field, kind in FIELDS[variant].items():
        if not isinstance(answer.get(field), kind):
            raise InvalidAnswer(f"missing or mistyped field: {field}")
    for span in answer.get("spans", []):
        if not isinstance(span, dict) or not isinstance(span.get("text"), str):
            raise InvalidAnswer("malformed span")
    return answer, strict


def json_inside(text: str, cause: json.JSONDecodeError):
    """Accepts text around the object, such as a Markdown fence."""
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        raise InvalidAnswer(f"invalid JSON: {cause.msg}") from cause


def locate_spans(answer: dict, response: str) -> int:
    """Adds the position of each span, or -1, and returns how many were not found."""
    missing = 0
    for span in answer.get("spans", []):
        start = response.find(span["text"]) if span["text"] else -1
        span["start"] = start
        span["end"] = start + len(span["text"]) if start >= 0 else -1
        missing += start < 0
    return missing
