import math
from typing import List


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def sigmoid_derivative(x: float) -> float:
    s = sigmoid(x)
    return s * (1 - s)


def relu(x: float) -> float:
    return max(0.0, x)


def relu_derivative(x: float) -> float:
    return 1.0 if x > 0 else 0.0


def leaky_relu(x: float, alpha: float = 0.01) -> float:
    return x if x > 0 else alpha * x


def leaky_relu_derivative(x: float, alpha: float = 0.01) -> float:
    return 1.0 if x > 0 else alpha


def tanh(x: float) -> float:
    return math.tanh(x)


def tanh_derivative(x: float) -> float:
    return 1 - math.tanh(x) ** 2


def softmax(arr: List[float]) -> List[float]:
    max_val = max(arr)
    exps = [math.exp(x - max_val) for x in arr]
    total = sum(exps)
    return [e / total for e in exps]


def elu(x: float, alpha: float = 1.0) -> float:
    return x if x >= 0 else alpha * (math.exp(x) - 1)


def elu_derivative(x: float, alpha: float = 1.0) -> float:
    return 1.0 if x >= 0 else alpha * math.exp(x)


def swish(x: float) -> float:
    return x * sigmoid(x)


def gelu(x: float) -> float:
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def activate(x: float, fn: str) -> float:
    fns = {
        "sigmoid": sigmoid,
        "relu": relu,
        "leaky_relu": leaky_relu,
        "tanh": tanh,
        "elu": elu,
        "swish": swish,
        "gelu": gelu,
    }
    if fn not in fns:
        raise ValueError(f"Unknown activation: {fn}")
    return fns[fn](x)
