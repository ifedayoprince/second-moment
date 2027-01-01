from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numpy import ndarray

if TYPE_CHECKING:
    from experiments.ml_kit.network import Network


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
    def net_init(
        self, net: Network, n_in: int | None = None, layer: Layer | None = None
    ) -> int:
        self.idx = len(net.layers)
        self.net = net
        if layer is not None:
            self.prev_layer = layer
            self.n_in = self.prev_layer.n
        if n_in is not None:
            self.n_in = n_in

        if self.n_in == 0:
            raise ValueError("Must provide either 'n_in' or 'layer' to initialize")

        self.net.optim_fn.state_init(
            self.idx, OptimStateType.WEIGHT, (self.n_in, self.n)
        )
        self.net.optim_fn.state_init(self.idx, OptimStateType.BIAS, (1, self.n))
        return self.n_in

    @abstractmethod
    def _activate(self, z: ndarray) -> ndarray:
        raise NotImplementedError

    @abstractmethod
    def _back_activation(self, prev_err: ndarray) -> ndarray:
        raise NotImplementedError

    def print(self) -> str:
        return (
            f"\n\n========= L{self.idx + 1} ({self.__class__.__name__}) =========\n"
            f"Weights:\n{self.weights}\n---\n"
            f"Biases:\n{self.biases}"
        )

    def loss(self) -> float:
        """
        For special layers like iNALU that need to punish the model for a certain reason.
        Outputs: loss
        """
        return 0

    def on_epoch_end(
        self,
        epoch: int,
        task_loss: float,
        total_loss: float,
        no_improve_epochs: int,
        no_improve_steps: int,
    ) -> bool:
        """
        Optional hook called at the end of each training epoch.
        Returns True if the layer reinitialized its weights.
        """
        return False

    def forward(self, prev_a: ndarray) -> tuple[ndarray, ndarray, float | None]:
        """
        Outputs: (preactivations, activations, additional_loss)
        """
        self._input = prev_a
        self._preacts = self._input @ self.weights + self.biases
        self._acts = self._activate(self._preacts)
        return (self._preacts, self._acts, None)

    def backward(
        self, prev_err: ndarray, skip_act_grad: bool = False
    ) -> tuple[ndarray, ndarray]:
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
        G_W = self._input.T @ G_Z
        G_B = np.sum(G_Z, axis=0, keepdims=True)
        G_A_n = G_Z @ self.weights.T

        self.weights -= self.net.optim_fn.optimize(self.idx, OptimStateType.WEIGHT, G_W)
        self.biases -= self.net.optim_fn.optimize(self.idx, OptimStateType.BIAS, G_B)
        return (G_A_n, G_Z)


class Loss(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def get_loss(self, output: ndarray, acts: ndarray, preacts: ndarray) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_losses(self, output: ndarray, acts: ndarray, preacts: ndarray) -> ndarray:
        raise NotImplementedError

    @abstractmethod
    def get_gradient(
        self, output: ndarray, acts: ndarray, preacts: ndarray
    ) -> tuple[ndarray, bool]:
        """
        Outputs: (G_OUT, is_act_grad)
        - G_OUT = G_A - Gradient of loss wrt activations of output layer (when is_act_grad = True)
        OR
        - G_OUT = G_Z - Gradient of loss wrt pre-activations of output layer (when is_act_grad = False)
        """
        raise NotImplementedError


class OptimStateType:
    WEIGHT = 0
    BIAS = 1


class ElemLogLevel:
    NONE = 0
    TRAIN_SUMMARY = 1
    OPTIM = 2


class Optimizer(ABC):
    def net_init(self, net: Network, lr: float):
        self.lr = lr
        self.net = net

    @abstractmethod
    def step(self):
        raise NotImplementedError

    @abstractmethod
    def state_init(self, layer: int, state_type: int, shape: tuple[int, int]):
        raise NotImplementedError

    @abstractmethod
    def optimize(self, layer: int, state_type: int, grad: ndarray):
        raise NotImplementedError
