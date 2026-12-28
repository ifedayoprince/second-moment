from __future__ import annotations

import numpy as np

from experiments.ml_kit.bce_loss import BCELoss
from experiments.ml_kit.network import Network
from experiments.ml_kit.relu_layer import ReLULayer
from experiments.ml_kit.sigmoid_layer import SigmoidLayer

xor_in = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).T
xor_out = np.array([0, 1, 1, 0]).reshape((1, -1))

net = Network(n_in=2)
net.add(ReLULayer(2, leaky_alpha=0.1))
net.add(SigmoidLayer(1))
net.add(BCELoss())

out = net.predict(xor_in)
print(out)

net.train(
    500,
    4,
    xor_in,
    xor_out,
    0.5,
    True
)

out = net.predict(xor_in)
print(out)
