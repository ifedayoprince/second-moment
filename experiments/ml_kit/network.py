from __future__ import annotations
from data_gen.utils.mj_utils import truncate

import math
import time

import numpy as np
from numpy import ndarray

from experiments.ml_kit.types import Layer, Loss, Optimizer


class Network:
    def __init__(self, n_in: int):
        self.layers: list[Layer] = []
        self.n_in = n_in

    def add(self, elem: Layer | Loss | Optimizer):
        if isinstance(elem, Layer):
            elem.net_init(
                self,
                self.n_in if len(self.layers) == 0 else self.layers[-1].n,
                self.layers[-1] if len(self.layers) > 0 else None,
            )
            self.layers.append(elem)
        elif isinstance(elem, Loss):
            self.loss_fn = elem
        elif isinstance(elem, Optimizer):
            self.optim_fn = elem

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

    def backward(self, loss_grad: ndarray, is_act_grad: bool = True):
        l_total = len(self.layers)
        grad = loss_grad
        for i in range(l_total):
            l = self.layers[-(i + 1)]
            (G_A_n, _) = l.backward(grad, not is_act_grad if i == 0 else False)
            grad = G_A_n

    def train(
        self,
        max_epochs: int,
        batch_size: int,
        inputs: ndarray,
        outputs: ndarray,
        lr: float,
        lr_decay: bool = True,
        loss_thresh: float | None = None,
        print_progress: bool = True,
    ):
        NUM_BATCHES = math.ceil(inputs.shape[1] / batch_size)
        self.optim_fn.net_init(lr=lr)

        best_loss = 0
        best_loss_cnt = 0
        start = time.perf_counter()
        for epoch in range(max_epochs + 1):
            perm = np.random.permutation(inputs.shape[1])
            shuffled_input = inputs[:, perm]
            shuffled_output = outputs[:, perm]

            batch_loss_sum = 0
            for batch in range(NUM_BATCHES):
                self.optim_fn.step()
                start_cut = batch * batch_size
                end_cut = min(inputs.shape[1], (batch + 1) * batch_size)

                data_in = shuffled_input[:, start_cut:end_cut]
                data_out = shuffled_output[:, start_cut:end_cut]

                (net_preact, net_act) = self.forward(data_in)
                (loss_grad, is_act_grad) = self.loss_fn.get_gradient(
                    data_out, net_act, net_preact
                )
                self.backward(loss_grad, is_act_grad)

                loss = self.loss_fn.get_loss(data_out, net_act, net_preact)
                batch_loss_sum += loss
                batch_loss = batch_loss_sum / NUM_BATCHES

            if print_progress and epoch % max(max_epochs // 100, 10) == 0:
                print(
                    f"Epoch {epoch:5d}/{max_epochs} | "
                    f"Loss: {batch_loss:.6f} | "
                    f"Elapsed: {(time.perf_counter() - start):.6f} seconds "
                )
                start = time.perf_counter()

            if (best_loss - loss) > 1e-12:
                best_loss = loss
                best_loss_cnt = 0
            else:
                best_loss_cnt += 1
            
            if loss_thresh is not None and batch_loss <= loss_thresh:
                break

            if best_loss_cnt >= 300:
                if lr > 1e-6:
                    lr *= 0.5
                    self.optim_fn.lr = lr
                    best_loss_cnt = 0
                    print(f"Epoch {epoch} | Loss stalled, reducing lr to {lr:.2e}")
                else:
                    print(f"Early stopping at epoch {epoch} | Loss: {loss:.6f}")
                    break

            if lr_decay and epoch == (max_epochs // 2):
                lr *= 0.1
                self.optim_fn.lr = lr
            elif lr_decay and epoch % (max_epochs // 5) == 0:
                lr *= 0.5
                self.optim_fn.lr = lr

    def test(
        self, inputs: ndarray, outputs: ndarray, thresh: float, gt=False
    ) -> tuple[float, float, float]:
        """
        Outputs:
        (min_loss, max_loss, accuracy)
        """
        (preacts, acts) = self.forward(inputs)
        losses = self.loss_fn.get_losses(outputs, acts, preacts)
        cond = (losses > thresh) if gt else (losses <= thresh)
        accuracy = np.sum(cond) / (losses.shape[0] * losses.shape[1])

        return (np.min(losses), np.max(losses), accuracy)

    def print(self):
        s = ""
        for i, l in enumerate(self.layers):
            s += (
                f"\n\n========= L{i + 1} ({l.__class__.__name__}) =========\n"
                f"Weights:\n{l.weights}\n---\n"
                f"Biases:\n{l.biases}"
            )
        print(f"Network has {len(self.layers)} layers" + s)
