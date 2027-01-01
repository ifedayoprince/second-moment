# Implementation of Improved Neural Arithmetic Unit (iNALU)
# - https://arxiv.org/html/2003.07629v1

from __future__ import annotations

import math

import numpy as np
from numpy import ndarray

from experiments.ml_kit.activations import d_sigmoid, d_tanh, sigmoid, sign, tanh
from experiments.ml_kit.network import Network
from experiments.ml_kit.types import Layer


def prod_except_i(Sm: ndarray):
    # For each position, we want the product of all elements except the one at i
    J, K = Sm.shape[0], Sm.shape[2]
    ones = np.ones((J, 1, K), dtype=Sm.dtype)

    # Prefix (all elements before i)
    prefix = np.concatenate([ones, np.cumprod(Sm[:, :-1, :], axis=1)], axis=1)

    # Suffix (all elements after i)
    S_rev = np.flip(Sm, axis=1)
    suffix_rev = np.concatenate([ones, np.cumprod(S_rev[:, :-1, :], axis=1)], axis=1)
    suffix = np.flip(suffix_rev, axis=1)

    return prefix * suffix


class NALULayer(Layer):
    def __init__(
        self,
        n: int,
        free_gate: bool = False,
        reinit_thresh: int = 10,
        reinit_every: int = 10,
        reinit_loss_thresh: float = 1e-4,
        reinit_steps: int | None = None,
        reg_epoch_thresh: int = 10,
        reg_loss_thresh: float = 1.0,
    ):
        """
        Inputs:
            - free_gate:
                When free_gate = True, the NALU uses the independent gating algorithm.
                When free_gate = False, it uses the input-dependent gating algorithm.
            - reinit_thresh:
                If loss does not improve after this amount of epochs (when reinit_steps is None),
                randomly reinitializes all weights (iNALU paper: 10 epochs / 10,000 steps).
            - reinit_every:
                Evaluate reinitialization condition every m-th epoch (iNALU paper: 10).
            - reinit_loss_thresh:
                Only reinitialize if loss is greater than this threshold (iNALU paper: 1e-4).
            - reinit_steps:
                Optional step-based patience (iNALU paper: 10000 steps). If set, overrides reinit_thresh.
            - reg_epoch_thresh:
                Minimum epochs before regularization can activate (iNALU paper: 10).
            - reg_loss_thresh:
                Activate regularization when training loss < threshold (iNALU paper: 1.0).
        """
        super().__init__(n)
        self.eps = 1e-7
        self.omega = 20
        self.reg_t = 20
        self.free_gate = free_gate
        self.reinit_thresh = reinit_thresh
        self.reinit_every = reinit_every
        self.reinit_loss_thresh = reinit_loss_thresh
        self.reinit_steps = reinit_steps
        self.reg_epoch_thresh = reg_epoch_thresh
        self.reg_loss_thresh = reg_loss_thresh
        self.reg_active = False
        self._epochs_since_reinit = 0

    def net_init(
        self, net: Network, n_in: int | None = None, layer: Layer | None = None
    ):
        inputs = super().net_init(net, n_in, layer)
        self.reinit(inputs)

    def reinit(self, n_in: int | None = None):
        # LeCun initialization
        inputs = self.n_in if n_in is None else n_in
        L = math.sqrt(3 / inputs)
        shape = (inputs, self.n)
        g_shape = (1, self.n) if self.free_gate else shape

        # Optimizer states
        self.net.optim_fn.state_init(self.idx, 1, g_shape)
        self.net.optim_fn.state_init(self.idx, 2, shape)
        self.net.optim_fn.state_init(self.idx, 3, shape)
        self.net.optim_fn.state_init(self.idx, 4, shape)
        self.net.optim_fn.state_init(self.idx, 5, shape)

        # Decision gate matrix
        self.weights_g = np.random.uniform(-L, L, g_shape)

        # Summation & Subtraction weights
        self.n_a = np.random.uniform(-L, L, shape)
        self.m_a = np.random.uniform(-L, L, shape)

        # Multiplication & Division weights
        self.n_m = np.random.uniform(-L, L, shape)
        self.m_m = np.random.uniform(-L, L, shape)

        self.reg_active = False
        self._epochs_since_reinit = 0

    def _sum_path(self, x: ndarray) -> ndarray:
        self.weights_a: ndarray = tanh(self.n_a) * sigmoid(self.m_a)
        self.acts_a = x @ self.weights_a
        return self.acts_a

    def _mul_path(self, x: ndarray) -> ndarray:
        self.weights_m: ndarray = tanh(self.n_m) * sigmoid(self.m_m)
        # Multiplication path chain cache used to avoid double calculations with obtaining gradients
        self.mul_cache = {}
        self.mul_cache["a"] = np.abs(x)
        self.mul_cache["b"] = np.maximum(self.mul_cache["a"], self.eps)
        self.mul_cache["c"] = np.log(self.mul_cache["b"]) @ self.weights_m
        # 'e' was chosen from my notes instead of 'd' for clarity when dealing with differentials (i.e. 'de' vs 'dd')
        self.mul_cache["e"] = np.minimum(self.mul_cache["c"], self.omega)
        self.acts_m = np.exp(self.mul_cache["e"])
        return self.acts_m

    def _activate(self, z: ndarray):
        if self.free_gate:
            self.gate: ndarray = sigmoid(self.weights_g)
        else:
            self.gate = sigmoid(z @ self.weights_g)

        acts_a = self._sum_path(z)
        acts_m = self._mul_path(z)

        # Multiplication Sign Matrix (batch, in, out)
        abs_m = np.abs(self.weights_m)[None, :, :]
        self.S_m: ndarray = (sign(z)[:, :, None] * abs_m) + (1 - abs_m)
        # Multiplication Sign Vector (batch, out)
        self.S_v = np.prod(self.S_m, axis=1)

        return self.gate * acts_a + (1 - self.gate) * acts_m * self.S_v

    def print(self) -> str:
        weights_a: ndarray = tanh(self.n_a) * sigmoid(self.m_a)
        weights_m: ndarray = tanh(self.n_m) * sigmoid(self.m_m)
        return (
            f"\n\n========= L{self.idx + 1} ({self.__class__.__name__}) =========\n"
            f"Sum. Path Weights:\n{weights_a}\n---\n"
            f"Mul. Path Weights:\n{weights_m}\n---\n"
            f"Gate Weights:\n{self.weights_g}\n---\n"
        )

    def _reg_loss(self, weight: ndarray) -> float:
        l = np.maximum(self.reg_t - np.abs(weight), 0)
        return np.sum(l) / (self.reg_t * l.size)

    def _d_reg_loss(self, weight: ndarray) -> ndarray:
        if not self.reg_active:
            return np.zeros(weight.shape)
        b = self.reg_t - np.abs(weight)
        l: ndarray = np.where(b >= 0, 1, 0) * sign(weight)
        return -l / (5 * self.reg_t * l.size)

    def loss(self) -> float:
        if not self.reg_active:
            return 0.0
        L_Na = self._reg_loss(self.n_a)
        L_Ma = self._reg_loss(self.m_a)
        L_Nm = self._reg_loss(self.n_m)
        L_Mm = self._reg_loss(self.m_m)
        L_g = self._reg_loss(self.weights_g)
        return (L_Na + L_Ma + L_Nm + L_Mm + L_g) / 5

    def on_epoch_end(
        self,
        epoch: int,
        task_loss: float,
        total_loss: float,
        no_improve_epochs: int,
        no_improve_steps: int,
    ) -> bool:
        self._epochs_since_reinit += 1

        # iNALU Section 3.3.5 & 4.1: evaluate every m-th epoch, reinitialize if loss > thresh
        # and hasn't improved for n steps / epochs.
        epochs_elapsed = epoch + 1
        patience_exceeded = (
            no_improve_steps >= self.reinit_steps
            if self.reinit_steps is not None
            else no_improve_epochs >= self.reinit_thresh
        )
        if (
            self.reinit_every > 0
            and epochs_elapsed % self.reinit_every == 0
            and patience_exceeded
            and task_loss > self.reinit_loss_thresh
        ):
            self.reinit()
            return True

        # iNALU Section 3.3.4 & 4.1: regularization is activated after 10 epochs
        # whenever the training loss L < 1.
        self.reg_active = (
            self._epochs_since_reinit >= self.reg_epoch_thresh
            and task_loss < self.reg_loss_thresh
        )
        return False

    def forward(self, prev_a: ndarray) -> tuple[ndarray, ndarray, float | None]:
        """
        Outputs: (preactivations, activations)
        """
        self._input = prev_a
        self._preacts = prev_a
        self._acts = self._activate(self._preacts)
        return (self._preacts, self._acts, self.loss())

    def backward(
        self, prev_err: ndarray, skip_act_grad: bool = False
    ) -> tuple[ndarray, ndarray]:
        G_L = prev_err
        G_g = G_L * (self.acts_a - self.acts_m * self.S_v)
        G_Aa = G_L * self.gate
        G_Am = G_L * (1 - self.gate) * self.S_v
        G_Sv = G_L * (1 - self.gate) * self.acts_m

        if self.free_gate:
            G_Z_g = np.zeros(self._input.shape)
            G_G = np.sum(G_g, axis=0, keepdims=True) * self.gate * (1 - self.gate)
        else:
            # d_sigmoid(self._input @ self.weights_g)
            gate_sig = G_g * self.gate * (1 - self.gate)
            G_Z_g = (
                gate_sig @ self.weights_g.T
            )  # Contribution of g to the gradient of the input Z
            G_G = self._input.T @ gate_sig  # Gradient of Gate matrix

        G_G = G_G + self._d_reg_loss(self.weights_g)
        G_Z_Aa = G_Aa @ self.weights_a.T
        G_Wa = self._input.T @ G_Aa
        G_Na = (G_Wa * d_tanh(self.n_a) * sigmoid(self.m_a)) + self._d_reg_loss(
            self.n_a
        )
        G_Ma = (G_Wa * tanh(self.n_a) * d_sigmoid(self.m_a)) + self._d_reg_loss(
            self.m_a
        )

        # Multiplication path
        intermediate_h = self.acts_m * np.where(self.mul_cache["c"] <= self.omega, 1, 0)
        intermediate_n = (
            (1 / self.mul_cache["b"])
            * np.where(self.mul_cache["a"] >= self.eps, 1, 0)
            * sign(self._input)
        )

        G_Wm_Am = np.log(self.mul_cache["b"]).T @ (G_Am * intermediate_h)

        G_Sm = G_Sv[:, None, :] * prod_except_i(self.S_m)
        G_Wm_Sm = np.sum(
            G_Sm
            * (sign(self._input) - 1)[:, :, None]
            * sign(self.weights_m)[None, :, :],
            axis=0,
        )

        G_Z_Am = (G_Am * intermediate_h) @ self.weights_m.T * intermediate_n

        G_Z = G_Z_g + G_Z_Aa + G_Z_Am
        G_Wm = G_Wm_Am + G_Wm_Sm
        G_Nm = (G_Wm * d_tanh(self.n_m) * sigmoid(self.m_m)) + self._d_reg_loss(
            self.n_m
        )
        G_Mm = (G_Wm * tanh(self.n_m) * d_sigmoid(self.m_m)) + self._d_reg_loss(
            self.m_m
        )

        self.weights_g -= self.net.optim_fn.optimize(self.idx, 1, self.clip(G_G, 0.1))
        self.n_a -= self.net.optim_fn.optimize(self.idx, 2, self.clip(G_Na, 0.1))
        self.m_a -= self.net.optim_fn.optimize(self.idx, 3, self.clip(G_Ma, 0.1))
        self.n_m -= self.net.optim_fn.optimize(self.idx, 4, self.clip(G_Nm, 0.1))
        self.m_m -= self.net.optim_fn.optimize(self.idx, 5, self.clip(G_Mm, 0.1))

        return (G_Z, G_Z)

    def clip(self, m: ndarray, max: float):
        return np.clip(m, -max, max)

    def _back_activation(self, prev_err: ndarray):
        pass
