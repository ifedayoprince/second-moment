import numpy as np
from numpy import ndarray


def sigmoid(z: ndarray):
    z = np.clip(z, -500, 500)
    return np.where(
        z >= 0,
        1 / (1 + np.exp(-z)),
        np.exp(z) / (1 + np.exp(z))
    )


def d_sigmoid(z: ndarray):
    a = sigmoid(z)
    return a * (1 - a)


def ReLU(z: ndarray, la: float = 0.0):
    return np.where(z > 0, z, la * z)


def d_ReLU(z: ndarray, la: float = 0.0):
    return np.where(z > 0, 1, la)


def tanh(z: ndarray):
    return np.sinh(z) / np.cosh(z)


def d_tanh(z: ndarray):
    a = tanh(z)
    return 1 - a * a


def sign(z: ndarray):
    return np.where(z >= 0, 1, -1)