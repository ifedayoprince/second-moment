from __future__ import annotations

import math

import numpy as np
from numpy import ndarray

from experiments.ml_kit.activations import d_sigmoid, sigmoid
from experiments.ml_kit.network import Network
from experiments.ml_kit.types import Layer


class SigmoidLayer(Layer):
    def __init__(self, n: int):
        super().__init__(n)
        self.biases = np.zeros((1, n))

    def net_init(self, net: Network, n_in: int | None = None, layer: Layer | None = None):
        inputs = super().net_init(net, n_in, layer)
        # Xavier (Glorot) initialization
        L = math.sqrt(6 / (self.n + inputs))
        self.weights = np.random.uniform(-L, L, (inputs, self.n))

    def _activate(self, z: ndarray):
        # Split by sign to handle large negative numbers (for numerical stability)
        return sigmoid(z)

    def _back_activation(self, prev_err: ndarray):
        return prev_err * d_sigmoid(self._acts)
