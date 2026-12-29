from __future__ import annotations

import math

import numpy as np
from numpy import ndarray

from experiments.ml_kit.network import Network
from experiments.ml_kit.types import Layer


class SigmoidLayer(Layer):
    def __init__(self, n: int):
        super().__init__(n)
        self.biases = np.zeros((n, 1))

    def net_init(self, net: Network, n_in: int | None = None, layer: Layer | None = None):
        inputs = super().net_init(net, n_in, layer)
        # Xavier (Glorot) initialization
        L = math.sqrt(6 / (self.n + inputs))
        self.weights = np.random.uniform(-L, L, (self.n, inputs))

    def _activate(self, z: ndarray):
        # Split by sign to handle large negative numbers (for numerical stability)
        return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))

    def _back_activation(self, prev_err: ndarray):
        return prev_err * self._acts * (1 - self._acts)
