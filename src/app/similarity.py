import math
from collections.abc import Sequence


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    scale_left = max(map(abs, left))
    scale_right = max(map(abs, right))
    if not scale_left or not scale_right:
        return 0.0
    normalized_left = [value / scale_left for value in left]
    normalized_right = [value / scale_right for value in right]
    cosine = math.fsum(a * b for a, b in zip(normalized_left, normalized_right, strict=True)) / (
        math.hypot(*normalized_left) * math.hypot(*normalized_right)
    )
    return min(1.0, max(-1.0, cosine))
