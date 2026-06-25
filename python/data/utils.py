import math
import random
import re
from typing import Any, Dict, List, Tuple


def normalize(arr: List[float]) -> List[float]:
    mn, mx = min(arr), max(arr)
    if mx == mn:
        return [0.0] * len(arr)
    return [(x - mn) / (mx - mn) for x in arr]


def standardize(arr: List[float]) -> List[float]:
    mean = sum(arr) / len(arr)
    std = math.sqrt(sum((x - mean) ** 2 for x in arr) / len(arr))
    if std == 0:
        return [0.0] * len(arr)
    return [(x - mean) / std for x in arr]


def one_hot_encode(index: int, num_classes: int) -> List[int]:
    vec = [0] * num_classes
    vec[index] = 1
    return vec


def shuffle(arr: List[Any]) -> List[Any]:
    out = arr[:]
    random.shuffle(out)
    return out


def batch(arr: List[Any], batch_size: int) -> List[List[Any]]:
    return [arr[i:i + batch_size] for i in range(0, len(arr), batch_size)]


def train_test_split(X: List[Any], y: List[Any], test_ratio: float = 0.2) -> Dict:
    indices = shuffle(list(range(len(X))))
    split_at = int(len(X) * (1 - test_ratio))
    train_idx, test_idx = indices[:split_at], indices[split_at:]
    return {
        "x_train": [X[i] for i in train_idx],
        "x_test": [X[i] for i in test_idx],
        "y_train": [y[i] for i in train_idx],
        "y_test": [y[i] for i in test_idx],
    }


def flatten(arr: List[Any]) -> List[Any]:
    out = []
    for item in arr:
        if isinstance(item, list):
            out.extend(flatten(item))
        else:
            out.append(item)
    return out


def transpose(matrix: List[List[Any]]) -> List[List[Any]]:
    return [list(row) for row in zip(*matrix)]


def pad_sequence(seq: List[Any], max_len: int, pad_value: Any = 0) -> List[Any]:
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [pad_value] * (max_len - len(seq))


def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return [t for t in text.split() if t]


def build_vocab(texts: List[str]) -> Dict[str, int]:
    vocab = {}
    idx = 1
    for text in texts:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = idx
                idx += 1
    return vocab


def text_to_sequence(text: str, vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(token, 0) for token in tokenize(text)]
