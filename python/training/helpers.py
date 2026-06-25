import math
import random
from typing import List, Dict, Callable, Any


def clip_gradient(grad: List[float], max_norm: float) -> List[float]:
    norm = math.sqrt(sum(g ** 2 for g in grad))
    if norm > max_norm:
        return [g * max_norm / norm for g in grad]
    return grad


def step_decay(initial_lr: float, epoch: int, drop_rate: float = 0.5, epoch_drop: int = 10) -> float:
    return initial_lr * (drop_rate ** math.floor(epoch / epoch_drop))


def exponential_decay(initial_lr: float, epoch: int, decay_rate: float = 0.96) -> float:
    return initial_lr * (decay_rate ** epoch)


def cosine_annealing_lr(initial_lr: float, epoch: int, max_epochs: int) -> float:
    return (initial_lr / 2) * (1 + math.cos(math.pi * epoch / max_epochs))


def warmup_schedule(initial_lr: float, epoch: int, warmup_epochs: int) -> float:
    if epoch < warmup_epochs:
        return initial_lr * (epoch / warmup_epochs)
    return initial_lr


def sgd_step(params: List[float], grads: List[float], velocity: List[float],
             lr: float, momentum: float = 0.9) -> List[float]:
    for i in range(len(params)):
        velocity[i] = momentum * velocity[i] - lr * grads[i]
        params[i] += velocity[i]
    return params


def adam_step(params: List[float], grads: List[float], state: Dict,
              lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999,
              eps: float = 1e-8) -> List[float]:
    state["t"] = state.get("t", 0) + 1
    state.setdefault("m", [0.0] * len(params))
    state.setdefault("v", [0.0] * len(params))

    for i in range(len(params)):
        state["m"][i] = beta1 * state["m"][i] + (1 - beta1) * grads[i]
        state["v"][i] = beta2 * state["v"][i] + (1 - beta2) * grads[i] ** 2
        m_hat = state["m"][i] / (1 - beta1 ** state["t"])
        v_hat = state["v"][i] / (1 - beta2 ** state["t"])
        params[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
    return params


def early_stop(losses: List[float], patience: int = 5) -> bool:
    if len(losses) < patience:
        return False
    recent = losses[-patience:]
    return all(l >= recent[0] for l in recent)


def epsilon_greedy(q_values: List[float], epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randint(0, len(q_values) - 1)
    return q_values.index(max(q_values))


def decay_epsilon(epsilon: float, min_epsilon: float = 0.01, decay_rate: float = 0.995) -> float:
    return max(min_epsilon, epsilon * decay_rate)
