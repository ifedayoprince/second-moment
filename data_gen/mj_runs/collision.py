import random
import sys
from datetime import date
from pathlib import Path
from typing import ClassVar, TypedDict

import mujoco as mj
import numpy as np
import pandas as pd
from mujoco.studio.viewer_handle import ViewerHandle

from ..utils.mj_utils import check_collision, get_collisions, truncate
from .runner import run_mjc_model


class Config:
    PERIOD: ClassVar[float] = 0.05  # in seconds - (20 Hz)
    PRECISION: ClassVar[int] = 5    # Store floats to 5 S.F.


class Record(TypedDict):
    time: float                     # in seconds
    ball1_mass: float               # in kg
    ball1_pos: list[float]          # [X, Z] in m
    ball1_vel: list[float]          # [X, Z] in m/s

    ball2_mass: float               # in kg
    ball2_pos: list[float]          # [X, Z] in m
    ball2_vel: list[float]          # [X, Z] in m/s

    label: str                      # string to label this record if applicable


class State:
    is_initialized = False

    ball1_id: ClassVar[int] = 0
    ball1_geom_id: ClassVar[int] = 0

    ball2_id: ClassVar[int] = 0
    ball2_geom_id: ClassVar[int] = 0

    balls_set: ClassVar[set[int]] = {0, 1}

    left_wall_id: ClassVar[int] = 0
    right_wall_id: ClassVar[int] = 0
    last_sim_time: ClassVar[float] = -Config.PERIOD  # capture the 0 mark as well

    episode_id: ClassVar[int] = 0
    records: ClassVar[list[Record]] = []

    @classmethod
    def record(cls, model: mj.MjModel, data: mj.MjData, label: str = "") -> None:
        ball1_vel = np.zeros(6)
        ball2_vel = np.zeros(6)
        ball1_pos = data.xpos[cls.ball1_id]
        ball2_pos = data.xpos[cls.ball2_id]

        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, State.ball1_id, ball1_vel, flg_local=0)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, State.ball2_id, ball2_vel, flg_local=0)

        record: Record = {
            "time": float(truncate(data.time, Config.PRECISION)),
            "label": label,

            "ball1_mass": float(truncate(model.body_mass[cls.ball1_id], Config.PRECISION)),
            "ball1_pos": truncate([ball1_pos[0], ball1_pos[2]], Config.PRECISION).tolist(),
            "ball1_vel": truncate([ball1_vel[3], ball1_vel[5]], Config.PRECISION).tolist(),

            "ball2_mass": float(truncate(model.body_mass[cls.ball2_id], Config.PRECISION)),
            "ball2_pos": truncate([ball2_pos[0], ball2_pos[2]], Config.PRECISION).tolist(),
            "ball2_vel": truncate([ball2_vel[3], ball2_vel[5]], Config.PRECISION).tolist(),
        }
        cls.records.append(record)

    @classmethod
    def save(cls) -> None:
        if len(cls.records) == 0:
            return
        
        df = pd.DataFrame(cls.records)
        output = Path(f"data_gen/output/collision/episode-{date.today().strftime("%Y%m%d")}E{cls.episode_id:0>4}")
        output.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output.with_suffix(".csv"), index=False)
        cls.records.clear()
        cls.episode_id += 1
        sys.exit(0)



def init(_: ViewerHandle, model: mj.MjModel, data: mj.MjData):
    max_velocity = 8
    data.joint("slide_x1").qvel = random.random() * max_velocity
    data.joint("slide_x2").qvel = -random.random() * max_velocity

    State.ball1_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball1_geom")
    State.ball2_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball2_geom")

    State.ball1_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball1")
    State.ball2_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball2")

    State.left_wall_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "wall_left_geom")
    State.right_wall_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "wall_right_geom")
    State.balls_set = {State.ball1_geom_id, State.ball2_geom_id}

    State.is_initialized = True


was_in_contact = False
had_wall_collision = False


def reload(_: ViewerHandle, __: mj.MjModel, ___: mj.MjData):
    global was_in_contact
    was_in_contact = False


def step(handle: ViewerHandle, model: mj.MjModel, data: mj.MjData):
    global was_in_contact, had_wall_collision

    if data.time - State.last_sim_time >= Config.PERIOD - 1e-9:
        State.record(model, data)
        State.last_sim_time = data.time

    if check_collision(data, State.balls_set) and not was_in_contact:
        was_in_contact = True
        print(f"Collision at {data.time:.4f}s")
        State.record(model, data, "collision")

    # Stop once any ball touches the wall
    collisions = get_collisions(
        data,
        [
            [{State.left_wall_id, State.ball1_geom_id}, "lwall_ball1"],
            [{State.left_wall_id, State.ball2_geom_id}, "lwall_ball2"],
            [{State.right_wall_id, State.ball1_geom_id}, "rwall_ball1"],
            [{State.right_wall_id, State.ball2_geom_id}, "rwall_ball2"],
        ],
    )
    if collisions and had_wall_collision == False:
        print(
            f"Wall collision at {data.time:.4f}s, stop data capture\n"
            f"    Collisions: {', '.join(collisions)}"
        )
        had_wall_collision = True
        State.save()


run_mjc_model("data_gen/mj_models/collision.xml", init, step, reload)
