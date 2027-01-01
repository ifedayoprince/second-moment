import numpy as np
from numpy import ndarray

from experiments.ml_kit.types import ElemLogLevel, Optimizer


class AdamOptim(Optimizer):
    def __init__(self, b1: float = 0.9, b2: float = 0.999):
        self.state = {}
        self.b1 = b1  # First moment decay
        self.b2 = b2  # Second moment decay
        self.t = 0

    def step(self):
        self.t += 1

    def state_init(self, layer: int, state_type: int, shape: tuple[int, int]):
        self.state[f"l{layer}$p{state_type}"] = [np.zeros(shape), np.zeros(shape)]

    def optimize(self, layer: int, state_type: int, grad: ndarray):
        if self.t == 0:
            raise RuntimeError("Step was not called on Adam optimizer")
            
        key = f"l{layer}$p{state_type}"
        state = self.state.get(key)
        if state is None:
            raise RuntimeError(f"Adam state ({state_type}) missing for layer {layer}")

        # 90% of the old velocity is kept, and 10% of the new gradient is added.
        # Consistent gradient directions accumulate speed; noisy oscillations cancel out.
        curr_m = self.b1 * state[0] + (1 - self.b1) * grad
        m_hat = curr_m / (1 - self.b1**self.t)

        # Tracks the typical magnitude (energy) of recent gradients for each individual weight, ignoring sign.
        curr_v = self.b2 * state[1] + (1 - self.b2) * (grad * grad)
        v_hat = curr_v / (1 - self.b2**self.t)

        self.state[key] = [curr_m, curr_v]
        eps = 1e-8
        fac = m_hat / (np.sqrt(v_hat) + eps)
        if self.net.is_training and self.net.training_log_level >= ElemLogLevel.OPTIM:
            print(f"|| ========= AdamOptimizer (l={layer}, p={state_type}) ========= ||\n"
                f"fac:\n{fac}"
            )
        return self.lr * fac
