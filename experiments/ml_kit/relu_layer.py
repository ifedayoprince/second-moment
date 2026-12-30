from __future__ import annotations
from experiments.ml_kit.activations import ReLU

import math

import numpy as np
from numpy import ndarray

from experiments.ml_kit.network import Network
from experiments.ml_kit.types import Layer


class ReLULayer(Layer):
    def __init__(self, n: int, leaky_alpha: float = 0):
        super().__init__(n)
        self.biases = np.zeros((1, n))
        self._leaky_alpha = leaky_alpha

    def net_init(self, net: Network, n_in: int | None = None, layer: Layer | None = None):
        inputs = super().net_init(net, n_in, layer)
        # He initialization
        L = math.sqrt(6 / ((1.0 + self._leaky_alpha**2) * inputs))
        self.weights = np.random.uniform(-L, L, (inputs, self.n))

    def _activate(self, z: ndarray):
        return ReLU(z, self._leaky_alpha)

    def _back_activation(self, prev_err: ndarray):
        return prev_err * np.where(self._preacts > 0, 1, self._leaky_alpha)

