# Implementation of Improved Neural Arithmetic Unit (iNALU)
# - https://arxiv.org/html/2003.07629v1

from __future__ import annotations
from experiments.ml_kit.activations import ReLU, sigmoid

import math

import numpy as np
from numpy import ndarray

from experiments.ml_kit.network import Network
from experiments.ml_kit.types import Layer


class NALULayer(Layer):
    def __init__(self, n: int):
        super().__init__(n)
        self.biases = np.zeros((1, n))

    def net_init(
        self, net: Network, n_in: int | None = None, layer: Layer | None = None
    ):
        inputs = super().net_init(net, n_in, layer)
        # LeCun initialization
        L = math.sqrt(3 / inputs)

        # Summation & Subtraction weights
        self.w_a = np.random.uniform(-L, L, (inputs, self.n))
        self.m_a = np.random.uniform(-L, L, (inputs, self.n))

        # Multiplication & Division weights
        self.w_m = np.random.uniform(-L, L, (inputs, self.n))
        self.m_m = np.random.uniform(-L, L, (inputs, self.n))

        # Decision gate matrix
        self.g = np.random.uniform(-L, L, (inputs, self.n))

        self.eps = 1e-8
        self.weights = np.random.uniform(-L, L, (inputs, self.n))

    def summative(self, x: ndarray) -> ndarray:
        weights = ReLU(self.w_a) * sigmoid(self.m_a)
        return x @ weights

    def multiplicative(self, x: ndarray) -> ndarray:
        weights = ReLU(self.w_a) * sigmoid(self.m_a)
        x_adjusted = np.log(np.abs(x) + self.eps)
        return np.exp(x_adjusted @ weights)

    def _activate(self, z: ndarray):
        gate = sigmoid(z @ self.g)
        a = self.summative(z)
        m = self.multiplicative(z)
        return gate * a + (1 - gate) * m

    def forward(self, prev_a: ndarray) -> tuple[ndarray, ndarray]:
        """
        Outputs: (preactivations, activations)
        """
        self.verify_init()
        self._preacts = prev_a
        self._acts = self._activate(self._preacts)
        return (self._preacts, self._acts)

    def _back_activation(self, prev_err: ndarray):
        return prev_err
