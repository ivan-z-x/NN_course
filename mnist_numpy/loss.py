"""Этап 3. Кросс-энтропия для многоклассовой классификации."""

import numpy as np


def softmax_cross_entropy(logits, labels):
    """Принимает логиты (B, C) и целые метки (B,) в диапазоне [0, C).

    Возвращает (loss, d_logits). loss — среднее по батчу, d_logits —
    градиент этого среднего по каждому элементу logits, форма (B, C).
    Вычисления должны оставаться устойчивыми для больших логитов.
    """
    batch_size = logits.shape[0]
    # Вычитание максимума строки не меняет softmax и защищает exp от переполнения.
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    rows = np.arange(batch_size)
    loss = -np.mean(log_probs[rows, labels])

    d_logits = np.exp(log_probs)
    d_logits[rows, labels] -= 1
    d_logits /= batch_size
    return float(loss), d_logits
