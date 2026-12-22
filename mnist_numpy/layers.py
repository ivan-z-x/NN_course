"""Этапы 1–2. От одного нейрона к полносвязному слою."""

import numpy as np


def relu(z):
    """Применяет ReLU поэлементно к скаляру или массиву."""
    return np.maximum(z, 0)


class Neuron:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights)
        self.bias = bias

    def forward(self, x):
        """Вход x формы (D,), выход — скаляр после ReLU."""
        z = np.dot(self.weights, x) + self.bias
        return relu(z)


class Dense:
    def __init__(self, n_inputs, n_outputs, rng):
        """Создаёт weights (D, H) и bias (H,); rng — np.random.Generator."""
        scale = np.sqrt(2.0 / n_inputs)
        self.weights = (rng.standard_normal((n_inputs, n_outputs)) * scale).astype(np.float32)
        self.bias = np.zeros(n_outputs, dtype=np.float32)
        self.x = None
        self.d_weights = None
        self.d_bias = None

    def forward(self, x):
        """Преобразует (B, D) в (B, H) и запоминает x для backward."""
        self.x = x
        return x @ self.weights + self.bias

    def backward(self, d_z):
        """По d_z (B, H) вычисляет self.d_weights, self.d_bias и возвращает d_x (B, D)."""
        # Каждый объект батча вносит вклад в общие параметры, поэтому суммируем по оси 0.
        # Деление на размер батча уже учтено в градиенте средней потери.
        self.d_weights = self.x.T @ d_z
        self.d_bias = d_z.sum(axis=0)
        return d_z @ self.weights.T


class ReLU:
    def forward(self, z):
        """Применяет relu и сохраняет информацию, нужную backward."""
        self.mask = z > 0
        return relu(z)

    def backward(self, d_a):
        """Возвращает d_z той же формы, что и d_a. Производная в нуле равна 0."""
        return d_a * self.mask
