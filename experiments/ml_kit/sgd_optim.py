from numpy import ndarray

from experiments.ml_kit.types import Optimizer


class SGDOptim(Optimizer):
    def step(self):
        pass
    
    def state_init(self, layer: int, state_type: int, shape: tuple[int, int]):
        pass

    def optimize(self, layer: int, state_type: int, grad: ndarray):
        return self.lr * grad
