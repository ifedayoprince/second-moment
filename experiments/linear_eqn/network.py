from experiments.ml_kit.adam_optim import AdamOptim
from experiments.ml_kit.sgd_optim import SGDOptim
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_gen.utils.mj_utils import truncate
from experiments.ml_kit.linear_layer import LinearLayer
from experiments.ml_kit.mse_loss import MSELoss
from experiments.ml_kit.network import Network
from experiments.ml_kit.relu_layer import ReLULayer

scales = [10, 100, 1000]

def load_file(scale: int) -> tuple[np.ndarray, np.ndarray]:
    folder = Path("experiments/linear_eqn")
    pattern = re.compile(rf"^scale-\d+S0*{scale}\.csv$")
    matched_file = next(
        (f for f in folder.iterdir() if f.is_file() and pattern.match(f.name)), None
    )
    if matched_file is None:
        raise ValueError(f"No dataset file found for scale {scale}")

    df = pd.read_csv(matched_file)
    X1: np.ndarray = df["X1"].to_numpy()
    X2: np.ndarray = df["X2"].to_numpy()
    X = np.array([X1, X2])
    Y: np.ndarray = df["Y"].to_numpy().reshape((1, -1))

    # Shuffle set
    perm = np.random.permutation(X.shape[1])
    X = X[:, perm]
    Y = Y[:, perm]
    return (X, Y)


# Load data
(x_init, y_init) = load_file(scales[0])
# Split into test and train
test_size = int(x_init.shape[1] * 0.25)
x_test1, x_train = x_init[:, 0:test_size], x_init[:, test_size:]
y_test1, y_train = y_init[:, 0:test_size], y_init[:, test_size:]

(x_test2, y_test2) = load_file(scales[1])
(x_test3, y_test3) = load_file(scales[2])


net = Network(2)
net.add(AdamOptim())
net.add(ReLULayer(2, leaky_alpha=0.1))
net.add(LinearLayer(1))
net.add(MSELoss())

net.train(
    max_epochs=10000,
    batch_size=1000,
    inputs=x_train,
    outputs=y_train,
    lr=0.01,
    loss_thresh=1e-5,
    print_progress=True,
)

min, max, accuracy = net.test(x_test1, y_test1, 0.1)
print(
    f"Scale 1 ({scales[0]}): \n"
    f"  - Accuracy: {float(truncate(accuracy * 100, 2))}%\n"
    f"  - Min. Loss: {float(min)}\n"
    f"  - Max. Loss {float(max)}\n"
)

min, max, accuracy = net.test(x_test2, y_test2, 0.1)
print(
    f"Scale 2 ({scales[1]}): \n"
    f"  - Accuracy: {float(truncate(accuracy * 100, 2))}%\n"
    f"  - Min. Loss: {float(min)}\n"
    f"  - Max. Loss {float(max)}\n"
)

min, max, accuracy = net.test(x_test3, y_test3, 0.1)
print(
    f"Scale 3 ({scales[2]}): \n"
    f"  - Accuracy: {float(truncate(accuracy * 100, 2))}%\n"
    f"  - Min. Loss: {float(min)}\n"
    f"  - Max. Loss {float(max)}\n"
)



net.print()