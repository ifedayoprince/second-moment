from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from data_gen.utils.mj_utils import truncate

PRECISION = 3

def generate(scale, size):
    X1 = np.random.uniform(-scale, scale, (size, 1))
    X2 = np.random.uniform(-scale, scale, (size, 1))

    Y = 4 * X1 + 10 * X2 + 15

    df = pd.DataFrame({
        "X1": truncate(X1, PRECISION).flatten(),
        "X2": truncate(X2, PRECISION).flatten(),
        "Y": truncate(Y, PRECISION).flatten()
    })
    out = Path(f"experiments/linear_eqn/scale-{date.today().strftime('%Y%m%d')}S{scale:0>5}")
    df.to_csv(out.with_suffix(".csv"), index=False)

generate(10, 40_000)
generate(100, 1000)
generate(1_000, 1000)
generate(10_000, 1000)
generate(100_000, 1000)
generate(1_000_000, 1000)
