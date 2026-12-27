import time
from collections.abc import Callable

import mujoco as mj
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web, messages
from mujoco.studio.viewer_handle import ViewerHandle


def run_mjc_model(
    filepath: str,
    init: Callable[[ViewerHandle, mj.MjModel, mj.MjData], None],
    step: Callable[[ViewerHandle, mj.MjModel, mj.MjData], None],
    reload: Callable[[ViewerHandle, mj.MjModel, mj.MjData], None]
):
    is_initialized = False
    with launch_web.launch(plugins=[studio_app.App()]) as handle:
        handle.dispatch(messages.LoadModelEvent(filepath))
        model, data = handle.sync()

        while handle.is_running():
            tick = time.perf_counter()
            model, data = handle.sync(model, data)

            if model is not None and data is not None:
                if data.time == 0:
                    init(handle, model, data)
                    if is_initialized == True:
                        reload(handle, model, data)
                    else:
                        is_initialized = True

                step(handle, model, data)
                mj.mj_step(model, data)

            if model is not None:
                elapsed = time.perf_counter() - tick
                time.sleep(max(0, model.opt.timestep - elapsed))
