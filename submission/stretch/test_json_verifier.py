"""S3: ca dương và các đầu ra JSON phải bị từ chối."""

import pytest

from submission.stretch.json_verifier import verify_json_quantity


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity": -12}', "-12"),
    (' { "net_quantity" : 0 } ', "0"),
])
def test_valid_quantity(text, answer):
    assert verify_json_quantity(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 12, "net_quantity": 12}', "12", False),
    ('{"net_quantity": true}', "1", False),
    ('{"net_quantity": 12}', "13", False),
    ('{"net_quantity": 12.0}', "12", False),
    ('{"net_quantity": "12"}', "12", False),
    ('{"net_quantity": 12, "extra": 1}', "12", False),
    ('{"net_quantity": 12}', "12", True),
    ('```json\n{"net_quantity": 12}\n```', "12", False),
    ('{"net_quantity": NaN}', "12", False),
    ('{"net_quantity": 12}', "012", False),
])
def test_rejects_invalid_quantity(text, answer, truncated):
    assert verify_json_quantity(text, answer, truncated) == 0.0
