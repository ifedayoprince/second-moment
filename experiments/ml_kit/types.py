from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy import ndarray


class Layer(ABC):
    def __init__(self, n: int) -> None:
        self.n = n
        self.n_in = 0
        self.weights = np.array([])
        self.biases = np.array([])
        self._input = np.array([])
        self._preacts = np.array([])
        self._acts = np.array([])

    @abstractmethod
    def net_init(self, n_in: int | None = None, layer: Layer | None = None) -> int:
        if layer is not None:
            self.prev_layer = layer
            self.n_in = self.prev_layer.n
            return self.n_in
        if n_in is not None:
            self.n_in = n_in
            return self.n_in
        
        raise ValueError("Must provide either 'n_in' or 'layer' to initialize")
    
    def verify_init(self):
        if self.weights.size == 0:
            raise RuntimeError("Linear layer not attached to any layer")
        
    @abstractmethod
    def _activate(self, z: ndarray) -> ndarray:
        raise NotImplementedError

    @abstractmethod
    def _back_activation(self, prev_err: ndarray) -> ndarray:
        raise NotImplementedError

    def forward(self, prev_a: ndarray) -> tuple[ndarray, ndarray]:
        """
            Outputs: (preactivations, activations)
        """
        self.verify_init()
        self._input = prev_a
        # print(prev_a)
        self._preacts = self.weights @ self._input + self.biases
        self._acts = self._activate(self._preacts)
        return (self._preacts, self._acts)

    def backward(self, prev_err: ndarray, lr: float, skip_act_grad: bool = False) -> tuple[ndarray, ndarray]:
        """
            - prev_err - the gradient dL/dA^(l) computed by layer l+1 
            Outputs:
            - G_A_n - Will be fed as prev_err to the layer before this in backprop
            - G_Z
        """
        if skip_act_grad:
            G_Z = prev_err
        else:
            G_Z = self._back_activation(prev_err)
        G_W = G_Z @ self._input.T
        G_B = G_Z @ np.ones((G_Z.shape[1], 1))
        G_A_n = self.weights.T @ G_Z

        self.weights -= lr * G_W
        self.biases -= lr * G_B
        return (G_A_n, G_Z)


class Loss(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def get_loss(self, output: ndarray, acts: ndarray, preacts: ndarray) -> float:
        raise NotImplementedError
    
    @abstractmethod
    def get_gradient(self, output: ndarray, acts: ndarray, preacts: ndarray) -> tuple[ndarray, bool]:
        """
            Outputs: (G_OUT, is_act_grad)
            - G_A - Gradient of loss wrt activations of output layer
            OR
            - G_Z - Gradient of loss wrt pre-activations of output layer
        """
        raise NotImplementedError
