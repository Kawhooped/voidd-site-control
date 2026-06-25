import math
from typing import List


def accuracy(predicted: List, actual: List) -> float:
    if len(predicted) != len(actual):
        raise ValueError("Array length mismatch")
    return sum(p == a for p, a in zip(predicted, actual)) / len(predicted)


def confusion_matrix(predicted: List[int], actual: List[int], num_classes: int) -> List[List[int]]:
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for p, a in zip(predicted, actual):
        matrix[a][p] += 1
    return matrix


def precision(predicted: List, actual: List, positive_class=1) -> float:
    tp = sum(p == positive_class and a == positive_class for p, a in zip(predicted, actual))
    fp = sum(p == positive_class and a != positive_class for p, a in zip(predicted, actual))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(predicted: List, actual: List, positive_class=1) -> float:
    tp = sum(p == positive_class and a == positive_class for p, a in zip(predicted, actual))
    fn = sum(p != positive_class and a == positive_class for p, a in zip(predicted, actual))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(predicted: List, actual: List, positive_class=1) -> float:
    p = precision(predicted, actual, positive_class)
    r = recall(predicted, actual, positive_class)
    return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0


def r2_score(predicted: List[float], actual: List[float]) -> float:
    mean_actual = sum(actual) / len(actual)
    ss_tot = sum((a - mean_actual) ** 2 for a in actual)
    ss_res = sum((a - p) ** 2 for p, a in zip(predicted, actual))
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def auc_roc(scores: List[float], actual: List[int]) -> float:
    paired = sorted(zip(scores, actual), key=lambda x: -x[0])
    pos = sum(1 for a in actual if a == 1)
    neg = len(actual) - pos
    if pos == 0 or neg == 0:
        return 0.0
    tp, fp, auc, prev_fp = 0, 0, 0, 0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
            auc += tp * (fp - prev_fp)
            prev_fp = fp
    return auc / (pos * neg)


def log_loss(predicted: List[float], actual: List[int], eps: float = 1e-15) -> float:
    total = 0.0
    for p, a in zip(predicted, actual):
        p = min(max(p, eps), 1 - eps)
        total -= a * math.log(p) + (1 - a) * math.log(1 - p)
    return total / len(predicted)
