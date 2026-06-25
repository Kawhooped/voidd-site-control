import math
from typing import List


def mse(predicted: List[float], actual: List[float]) -> float:
    if len(predicted) != len(actual):
        raise ValueError("Array length mismatch")
    return sum((p - a) ** 2 for p, a in zip(predicted, actual)) / len(predicted)


def mse_derivative(predicted: List[float], actual: List[float]) -> List[float]:
    n = len(predicted)
    return [2 * (p - a) / n for p, a in zip(predicted, actual)]


def mae(predicted: List[float], actual: List[float]) -> float:
    if len(predicted) != len(actual):
        raise ValueError("Array length mismatch")
    return sum(abs(p - a) for p, a in zip(predicted, actual)) / len(predicted)


def binary_cross_entropy(predicted: List[float], actual: List[float], eps: float = 1e-15) -> float:
    if len(predicted) != len(actual):
        raise ValueError("Array length mismatch")
    total = 0.0
    for p, a in zip(predicted, actual):
        p = min(max(p, eps), 1 - eps)
        total -= a * math.log(p) + (1 - a) * math.log(1 - p)
    return total / len(predicted)


def categorical_cross_entropy(predicted: List[float], actual: List[float], eps: float = 1e-15) -> float:
    if len(predicted) != len(actual):
        raise ValueError("Array length mismatch")
    return -sum(a * math.log(max(p, eps)) for p, a in zip(predicted, actual))


def huber_loss(predicted: List[float], actual: List[float], delta: float = 1.0) -> float:
    total = 0.0
    for p, a in zip(predicted, actual):
        err = abs(p - a)
        total += 0.5 * err ** 2 if err <= delta else delta * (err - 0.5 * delta)
    return total / len(predicted)


def hinge_loss(predicted: List[float], actual: List[float]) -> float:
    return sum(max(0, 1 - a * p) for p, a in zip(predicted, actual)) / len(predicted)
