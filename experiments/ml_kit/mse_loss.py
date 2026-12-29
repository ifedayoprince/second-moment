import numpy as np
from numpy import ndarray

from experiments.ml_kit.types import Loss


class MSELoss(Loss):
    def __init__(self):
        pass

    def get_loss(self, output: ndarray, acts: ndarray, preacts: ndarray) -> float:
        L_all = (acts - output) ** 2
        L = np.mean(np.sum(L_all, axis=0))
        return L

    def get_losses(self, output: ndarray, acts: ndarray, preacts: ndarray):
        return np.sqrt((acts - output) ** 2)

    def get_gradient(self, output: ndarray, acts: ndarray, preacts: ndarray):
        m = acts.shape[1]
        G_L = 2 * (acts - output) / m
        return (G_L, False)
