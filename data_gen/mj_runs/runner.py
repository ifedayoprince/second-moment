import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import mujoco as mj
import pandas as pd
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web, messages

from data_gen.utils.mj_utils import truncate


def run_mjc_model(
    filepath: str,
    init: Callable[[mj.MjModel, mj.MjData, mj.MjSpec | None], Any],
    step: Callable[[mj.MjModel, mj.MjData], Any | None],
    reload: Callable[[mj.MjModel, mj.MjData], None],
):
    is_initialized = False

    with launch_web.launch(plugins=[studio_app.App()]) as handle:
        spec = mj.MjSpec.from_file(filepath)
        model = spec.compile()
        data = mj.MjData(model)
        handle.sync(model, data)
        handle.dispatch(messages.LoadModelEvent())

        while handle.is_running():
            tick = time.perf_counter()
            model, data = handle.sync(model, data)

            if model is not None and data is not None:
                if data.time == 0:
                    if is_initialized == True:
                        reload(model, data)
                    else:
                        is_initialized = True

                    model, data = init(model, data, spec)
                    mj.mj_forward(model, data)

                    handle.sync(model, data)
                    handle.dispatch(messages.LoadModelEvent())

                result = step(model, data)
                if result is not None:
                    print("Result returned. Aborting.")
                    # return

                mj.mj_step(model, data)

            if model is not None:
                elapsed = time.perf_counter() - tick
                time.sleep(max(0, model.opt.timestep - elapsed))


def run_mjc_model_headless(
    run_id: str,
    filepath: str,
    init: Callable[[mj.MjModel, mj.MjData, mj.MjSpec | None], Any],
    step: Callable[[mj.MjModel, mj.MjData], Any | None],
    max_sim_time: float = 60,  # max time in seconds
) -> Any | None:
    spec = mj.MjSpec.from_file(filepath)
    model = spec.compile()
    data = mj.MjData(model)
    return exec_mjc_model_headless(run_id, model, data, init, step, max_sim_time, spec)


def exec_mjc_model_headless(
    run_id: str,
    model: mj.MjModel,
    data: mj.MjData,
    init: Callable[[mj.MjModel, mj.MjData, mj.MjSpec | None], Any],
    step: Callable[[mj.MjModel, mj.MjData], Any | None],
    max_sim_time: float = 60,  # max time in seconds
    spec: mj.MjSpec | None = None
) -> Any | None:
    print(f"[Run {run_id}]: Running MJC")
    model, data = init(model, data, spec)
    mj.mj_forward(model, data)

    start_tick = time.perf_counter()
    while True:
        if data.time >= max_sim_time:
            print(f"[Run {run_id}]: Max time reached. Stopping.")
            break

        result = step(model, data)
        if result is not None:
            print(
                f"[Run {run_id}]: Result returned in {float(truncate(time.perf_counter() - start_tick))}s."
            )
            return result

        mj.mj_step(model, data)
    return None


def batch_run_mjc(
    model_file: str,
    out_dir: str,
    init: Callable[[mj.MjModel, mj.MjData, mj.MjSpec | None], Any],
    step: Callable[[mj.MjModel, mj.MjData], Any | None],
    max_episodes: int = 10,
    batch_size: int = 10,
    max_sim_time: float = 60,  # max time in seconds
) -> Any | None:
    spec = mj.MjSpec.from_file(model_file)
    model = spec.compile()
    data = mj.MjData(model)

    start = time.perf_counter()

    curr_batch_idx = 0
    curr_batch_records = []

    def save_batch():
        if not curr_batch_records:
            return
        df = pd.DataFrame(curr_batch_records)
        output = Path(
            f"{out_dir}/episode-{date.today().strftime('%Y%m%d')}B{curr_batch_idx:0>4}"
        )
        output.parent.mkdir(parents=True, exist_ok=True)

        df.to_parquet(output.with_suffix(".parquet"), index=False)

    for episode_id in range(max_episodes):
        mj.mj_resetData(model, data)
        records = exec_mjc_model_headless(
            f"ep{episode_id}", model, data, init, step, max_sim_time, spec
        )

        if records is not None:
            for step_idx, rec in enumerate(records):
                rec["step_idx"] = step_idx
                rec["episode_id"] = episode_id
            curr_batch_records.extend(records)

        if (episode_id + 1) % batch_size == 0:
            save_batch()
            curr_batch_idx += 1
            curr_batch_records.clear()

    # Save last batch if incomplete
    if len(curr_batch_records) > 0:
        save_batch()
        curr_batch_idx += 1

    print(f"\n\nGenerated {curr_batch_idx} batches in {time.perf_counter() - start}s.")
