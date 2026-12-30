import numpy as np
from numpy import ndarray


def sigmoid(z: ndarray):
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))

def ReLU(z: ndarray, la: float = 0.0):
    return np.where(z > 0, z, la * z)

def tanh(z: ndarray):
    return np.sinh(z)/np.cosh(z)