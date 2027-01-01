from __future__ import annotations

import math
import time

import numpy as np
from numpy import ndarray

from experiments.ml_kit.types import ElemLogLevel, Layer, Loss, Optimizer


class Network:
    def __init__(self, n_in: int):
        self.layers: list[Layer] = []
        self.n_in = n_in

    def on_invoke(self, inputs: ndarray, outputs: ndarray) -> tuple[ndarray, ndarray]:
        return (inputs, outputs)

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
        (_, out, __) = self.forward(inputs)
        return out

    def forward(self, inputs: ndarray) -> tuple[ndarray, ndarray, float]:
        """
        Output: (preact, acts, additional_loss)
        Preactivations and activations of the last layer
        """
        add_loss = 0
        prev_out: tuple[ndarray, ndarray] = (inputs, inputs)
        for l in self.layers:
            out = l.forward(prev_out[1])
            prev_out = (out[0], out[1])
            if out[2] is not None:
                add_loss += out[2]
        return (*prev_out, add_loss)

    def backward(self, loss_grad: ndarray, is_act_grad: bool = True):
        grad = loss_grad
        for i, l in enumerate(reversed(self.layers)):
            (G_A_n, _) = l.backward(grad, bool(i == 0 and not is_act_grad))
            grad = G_A_n

    def train(
        self,
        max_epochs: int,
        batch_size: int,
        inputs: ndarray,
        outputs: ndarray,
        lr: float,
        loss_thresh: float | None = None,
        print_progress: bool = True,
        training_log_level: int = ElemLogLevel.TRAIN_SUMMARY,
    ):
        inputs, outputs = self.on_invoke(inputs, outputs)
        NUM_BATCHES = math.ceil(inputs.shape[0] / batch_size)
        self.optim_fn.net_init(self, lr)
        self.is_training = True
        self.should_log = False
        self.training_log_level = training_log_level

        best_loss = float("inf")
        best_loss_cnt = 0
        no_improve_steps = 0
        start = time.perf_counter()
        for epoch in range(max_epochs + 1):
            perm = np.random.permutation(inputs.shape[0])
            shuffled_input = inputs[perm, :]
            shuffled_output = outputs[perm, :]
            log_epoch = print_progress and epoch % max(max_epochs // 100, 10) == 0

            batch_loss_sum = 0.0
            task_loss_sum = 0.0
            for batch in range(NUM_BATCHES):
                self.optim_fn.step()
                start_cut = batch * batch_size
                end_cut = min(inputs.shape[0], (batch + 1) * batch_size)

                data_in = shuffled_input[start_cut:end_cut, :]
                data_out = shuffled_output[start_cut:end_cut, :]

                if log_epoch and batch == 0 and self.training_log_level > ElemLogLevel.TRAIN_SUMMARY:
                    print("\n\n")
                    self.should_log = True

                (net_preact, net_act, additional_loss) = self.forward(data_in)
                (loss_grad, is_act_grad) = self.loss_fn.get_gradient(
                    data_out, net_act, net_preact
                )
                self.backward(loss_grad, is_act_grad)
                self.should_log = False

                task_loss = self.loss_fn.get_loss(data_out, net_act, net_preact)
                loss = task_loss + additional_loss
                task_loss_sum += task_loss
                batch_loss_sum += loss
            batch_loss = batch_loss_sum / NUM_BATCHES
            epoch_task_loss = task_loss_sum / NUM_BATCHES

            if log_epoch and self.training_log_level >= ElemLogLevel.TRAIN_SUMMARY:
                print(
                    f"Epoch {epoch:5d}/{max_epochs} | "
                    f"Loss: {batch_loss:.6f} | "
                    f"Elapsed: {(time.perf_counter() - start):.6f} seconds "
                )
                start = time.perf_counter()

            if (best_loss - epoch_task_loss) > 1e-12:
                best_loss = epoch_task_loss
                best_loss_cnt = 0
                no_improve_steps = 0
            else:
                best_loss_cnt += 1
                no_improve_steps += NUM_BATCHES

            if loss_thresh is not None and epoch_task_loss <= loss_thresh:
                break

            reinitialized = False
            for l in self.layers:
                if l.on_epoch_end(
                    epoch, epoch_task_loss, batch_loss, best_loss_cnt, no_improve_steps
                ):
                    reinitialized = True
                    if print_progress and self.training_log_level >= ElemLogLevel.TRAIN_SUMMARY:
                        print(
                            f"Epoch {epoch:5d}/{max_epochs} | "
                            f"Reinitialized L{l.idx + 1} ({l.__class__.__name__}) | "
                            f"Task Loss: {epoch_task_loss:.6f}"
                        )
            if reinitialized:
                best_loss = float("inf")
                best_loss_cnt = 0
                no_improve_steps = 0

            if best_loss_cnt >= 300 and lr < 1e-8:
                print(f"Early stopping at epoch {epoch} | Loss: {batch_loss:.6f}")
                break
            lr *= 0.999
            self.optim_fn.lr = lr

    def test(
        self, inputs: ndarray, outputs: ndarray, thresh: float, 
        ref_y: ndarray | None = None, gt=False
    ) -> tuple[float, float, float]:
        """
        Outputs:
        (min_loss, max_loss, accuracy)
        """
        inputs, outputs = self.on_invoke(inputs, outputs)
        (preacts, acts, additional_loss) = self.forward(inputs)
        if ref_y is not None:
            outputs = outputs * ref_y
            acts = acts * ref_y
            preacts = preacts * ref_y
        losses = self.loss_fn.get_losses(outputs, acts, preacts)
        losses = losses + additional_loss
        cond = (losses > thresh) if gt else (losses <= thresh)
        accuracy = np.sum(cond) / (losses.shape[0] * losses.shape[1])

        return (np.min(losses), np.max(losses), accuracy)

    def print(self):
        s = ""
        for i, l in enumerate(self.layers):
            s += l.print()
        d = f"Network has {len(self.layers)} layers" + s
        print(d)
        return d
