import json

import pytest

from verdict import InvalidAnswer, locate_spans, parse_answer

FULL = {"rationale": "x", "spans": [], "is_hallucinated": False, "hallucination_probability": 0}


def test_accepts_the_schema():
    assert parse_answer(json.dumps(FULL), "full") == (FULL, True)
    assert parse_answer(' {"is_hallucinated": true}\n', "verdict") == ({"is_hallucinated": True}, True)


def test_accepts_text_around_the_object_but_reports_it():
    assert parse_answer('```json\n{"is_hallucinated": true}\n```', "verdict") == ({"is_hallucinated": True}, False)


@pytest.mark.parametrize("text", [
    "", "no JSON here", '{"is_hallucinated": tr', "[true]", "{}",
    '{"is_hallucinated": "true"}', '{"is_hallucinated": 1}',
])
def test_rejects_anything_without_a_verdict(text):
    with pytest.raises(InvalidAnswer):
        parse_answer(text, "verdict")


@pytest.mark.parametrize("change", [{"spans": None}, {"spans": ["text"]}, {"spans": [{"text": 1}]}, {"rationale": 3}])
def test_rejects_malformed_full_answers(change):
    with pytest.raises(InvalidAnswer):
        parse_answer(json.dumps(FULL | change), "full")


def test_locates_spans():
    answer = {"spans": [{"text": "bc"}, {"text": "zz"}, {"text": ""}]}
    assert locate_spans(answer, "abcd") == 2
    assert [(span["start"], span["end"]) for span in answer["spans"]] == [(1, 3), (-1, -1), (-1, -1)]
