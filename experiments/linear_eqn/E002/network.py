import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data_gen.utils.mj_utils import truncate
from experiments.ml_kit.adam_optim import AdamOptim
from experiments.ml_kit.linear_layer import LinearLayer
from experiments.ml_kit.mse_loss import MSELoss
from experiments.ml_kit.nalu_layer import NALULayer
from experiments.ml_kit.network import Network
from experiments.ml_kit.relu_layer import ReLULayer

scales = [10, 100, 1_000, 10_000, 100_000, 1_000_000]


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
    X = np.column_stack([X1, X2])
    Y: np.ndarray = df["Y"].to_numpy().reshape((-1, 1))

    # Shuffle set
    perm = np.random.permutation(X.shape[0])
    X = X[perm, :]
    Y = Y[perm, :]
    return (X, Y)


# Load data
(x_init, y_init) = load_file(scales[0])
# Split into test and train
test_size = int(x_init.shape[0] * 0.25)
x_test1, x_train = x_init[0:test_size, :], x_init[test_size:, :]
y_test1, y_train = y_init[0:test_size, :], y_init[test_size:, :]


net = Network(2)
net.add(AdamOptim())
# net.add(ReLULayer(2, leaky_alpha=0.1))
net.add(NALULayer(1))
net.add(MSELoss())


def train(ref: np.ndarray):
    net.on_invoke = lambda inputs, outputs: (
        inputs / ref[:, :-1],
        outputs / ref[:, -1],
    )
    net.train(
        max_epochs=1000,
        batch_size=1000,
        inputs=x_train,
        outputs=y_train,
        lr=1.5,
        loss_thresh=1e-8,
        print_progress=True,
    )


ref = np.array([[4, 6, 1]])
max_exp = 10
report = ""
for ex in range(max_exp):
    train(ref)
    n = net.print()

    report += f"## REF = {ref}:\n{n}\n\n"

    for i, scale in enumerate(scales):
        test_x, test_y = x_test1, y_test1
        if i > 0:
            (test_x, test_y) = load_file(scale)

        min, max, accuracy = net.test(test_x, test_y, 0.1, ref_y=ref[:, -1])
        d = (
            f"Scale {i + 1} ({scale}): \n"
            f"  - Accuracy: {float(truncate(accuracy * 100, 2))}%\n"
            f"  - Min. Loss: {float(min)}\n"
            f"  - Max. Loss {float(max)}\n"
        )
        report += d
    report += "\n\n"
    ref *= 10


report_file = Path(
    f"experiments/linear_eqn/E002/ref_run-{date.today().strftime('%Y%m%d')}.md"
)
report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text(report, encoding="utf-8")
