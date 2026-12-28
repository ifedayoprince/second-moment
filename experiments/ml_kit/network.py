from __future__ import annotations

import math
import time

import numpy as np
from numpy import ndarray

from experiments.ml_kit.types import Layer, Loss


class Network:
    def __init__(self, n_in: int):
        self.layers: list[Layer] = []
        self.n_in = n_in

    def add(self, elem: Layer | Loss):
        if isinstance(elem, Layer):
            elem.net_init(
                self.n_in if len(self.layers) == 0 else self.layers[-1].n,
                self.layers[-1] if len(self.layers) > 0 else None,
            )
            self.layers.append(elem)
        elif isinstance(elem, Loss):
            self.loss_fn = elem

    def predict(self, inputs: ndarray):
        (_, out) = self.forward(inputs)
        return out

    def forward(self, inputs: ndarray) -> tuple[ndarray, ndarray]:
        """
        Output: (preact, acts)
        Preactivations and activations of the last layer
        """
        prev_out: tuple[ndarray, ndarray] = (inputs, inputs)
        for l in self.layers:
            prev_out = l.forward(prev_out[1])
        return prev_out

    def backward(self, loss_grad: ndarray, lr: float, is_act_grad: bool = True):
        l_total = len(self.layers)
        grad = loss_grad
        for i in range(l_total):
            l = self.layers[-(i + 1)]
            (G_A_n, _) = l.backward(grad, lr, not is_act_grad if i == 0 else False)
            grad = G_A_n

    def train(
        self,
        max_epochs: int,
        batch_size: int,
        inputs: ndarray,
        outputs: ndarray,
        lr: float,
        print_progress: bool = True,
    ):
        NUM_BATCHES = math.ceil(inputs.shape[1] / batch_size)
        
        start = time.perf_counter()
        for epoch in range(max_epochs + 1):
            perm = np.random.permutation(inputs.shape[1])
            shuffled_input = inputs[:, perm]
            shuffled_output = outputs[:, perm]

            batch_loss_sum = 0
            for batch in range(NUM_BATCHES):
                start_cut = batch * batch_size
                end_cut = min(inputs.shape[1], (batch + 1) * batch_size)

                data_in = shuffled_input[:, start_cut:end_cut]
                data_out = shuffled_output[:, start_cut:end_cut]

                (net_preact, net_act) = self.forward(data_in)
                (loss_grad, is_act_grad) = self.loss_fn.get_gradient(
                    data_out, net_act, net_preact
                )
                self.backward(loss_grad, lr, is_act_grad)

                loss = self.loss_fn.get_loss(data_out, net_act, net_preact)
                batch_loss_sum += loss

            if (
                print_progress
                and epoch % max(max_epochs // 100, 10) == 0
            ):
                batch_loss = batch_loss_sum / NUM_BATCHES
                print(
                f"Epoch {epoch:5d}/{max_epochs} | "
                f"Loss: {batch_loss:.6f} | "
                f"Elapsed: {(time.perf_counter() - start):.6f} seconds "
                )
                start = time.perf_counter()
