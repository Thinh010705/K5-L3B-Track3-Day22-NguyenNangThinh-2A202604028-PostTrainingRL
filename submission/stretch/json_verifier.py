"""S3: verifier cho một số lượng ròng ở dạng JSON."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    """Dựng object JSON và từ chối khóa trùng ở mọi cấp."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Khóa JSON bị lặp")
        result[key] = value
    return result


def _reject_constant(value):
    """Từ chối NaN/Infinity vốn được json.loads cho phép mặc định."""
    raise ValueError(f"Hằng JSON không hợp lệ: {value}")


def verify_json_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đúng object JSON chỉ có ``net_quantity`` kiểu số nguyên.

    Không nhận lời dẫn, code fence, khóa thừa, khóa trùng, bool, số thực,
    giá trị sai hoặc completion bị cắt. ``answer`` phải là số nguyên C0 chuẩn.
    """
    if (not isinstance(text, str) or not isinstance(answer, str)
            or type(truncated) is not bool or truncated
            or verify_integer(answer, answer) != 1.0):
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    except (TypeError, ValueError):
        return 0.0
    return float(isinstance(value, dict) and set(value) == {"net_quantity"}
                 and type(value["net_quantity"]) is int
                 and value["net_quantity"] == int(answer))
