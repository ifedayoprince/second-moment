from typing import ClassVar, TypedDict

import mujoco as mj
import numpy as np

from ..utils.mj_utils import check_collision, get_collisions, truncate
from .runner import batch_run_mjc, run_mjc_model


class Config:
    PERIOD: ClassVar[float] = 0.05  # in seconds - (20 Hz)
    PRECISION: ClassVar[int] = 5  # Store floats to 5 S.F.


class EventFlag:
    NONE = 0
    BALL_COLLISION = 1
    WALL_COLLISION = 2


class Record(TypedDict):
    time: float  # in seconds
    ball1_mass: float  # in kg
    ball1_pos: list[float]  # [X, Z] in m
    ball1_vel: list[float]  # [X, Z] in m/s

    ball2_mass: float  # in kg
    ball2_pos: list[float]  # [X, Z] in m
    ball2_vel: list[float]  # [X, Z] in m/s

    event_flag: int


class State:
    had_ball_collision: ClassVar[bool] = False
    had_wall_collision: ClassVar[bool] = False
    last_sim_time: ClassVar[float] = -Config.PERIOD  # capture the 0 mark as well

    records: ClassVar[list[Record]] = []

    ball1_id: ClassVar[int] = 0
    ball1_geom_id: ClassVar[int] = 0

    ball2_id: ClassVar[int] = 0
    ball2_geom_id: ClassVar[int] = 0

    balls_set: ClassVar[set[int]] = {0, 1}

    left_wall_id: ClassVar[int] = 0
    right_wall_id: ClassVar[int] = 0

    @classmethod
    def record(
        cls, model: mj.MjModel, data: mj.MjData, label: int = EventFlag.NONE
    ) -> None:
        ball1_vel = np.zeros(6)
        ball2_vel = np.zeros(6)
        ball1_pos = data.xpos[cls.ball1_id]
        ball2_pos = data.xpos[cls.ball2_id]

        mj.mj_objectVelocity(
            model, data, mj.mjtObj.mjOBJ_BODY, State.ball1_id, ball1_vel, flg_local=0
        )
        mj.mj_objectVelocity(
            model, data, mj.mjtObj.mjOBJ_BODY, State.ball2_id, ball2_vel, flg_local=0
        )

        record: Record = {
            "time": float(truncate(data.time, Config.PRECISION)),
            "event_flag": label,
            "ball1_mass": float(
                truncate(model.body_mass[cls.ball1_id], Config.PRECISION)
            ),
            "ball1_pos": truncate(
                [ball1_pos[0], ball1_pos[2]], Config.PRECISION
            ).tolist(),
            "ball1_vel": truncate(
                [ball1_vel[3], ball1_vel[5]], Config.PRECISION
            ).tolist(),
            "ball2_mass": float(
                truncate(model.body_mass[cls.ball2_id], Config.PRECISION)
            ),
            "ball2_pos": truncate(
                [ball2_pos[0], ball2_pos[2]], Config.PRECISION
            ).tolist(),
            "ball2_vel": truncate(
                [ball2_vel[3], ball2_vel[5]], Config.PRECISION
            ).tolist(),
        }
        cls.records.append(record)

    @classmethod
    def reset(cls) -> None:
        cls.records.clear()
        cls.had_wall_collision = False
        cls.had_ball_collision = False
        cls.last_sim_time = -Config.PERIOD


def init(model: mj.MjModel, data: mj.MjData, spec: mj.MjSpec | None):
    State.reset()
    min_dist = 3
    max_dist = 9

    min_vel = 0.5
    max_vel = 8

    min_mass = 1
    max_mass = 10

    if spec is not None:
        # Randomize mass
        m1 = float(truncate(np.random.uniform(min_mass, max_mass), 2))
        m2 = float(truncate(np.random.uniform(min_mass, max_mass), 2))
        spec.geom("ball1_geom").mass = m1
        spec.geom("ball2_geom").mass = m2

        model = spec.compile()
        data = mj.MjData(model)

    p1 = np.random.uniform(min_dist / 2, max_dist)
    p2 = np.random.uniform(min_dist / 2, max_dist)

    if np.random.random() < 0.5:
        ball1_x_pos, ball2_x_pos = -p1, p2
    else:
        ball1_x_pos, ball2_x_pos = p1, -p2

    vel1 = np.random.uniform(min_vel, max_vel)
    vel2 = np.random.uniform(min_vel, max_vel)

    ball1_x_vel = vel1 if ball1_x_pos < 0 else -vel1
    ball2_x_vel = vel2 if ball2_x_pos < 0 else -vel2

    data.joint("slide_x1").qvel = ball1_x_vel
    data.joint("slide_x2").qvel = ball2_x_vel
    data.joint("slide_x1").qpos = ball1_x_pos
    data.joint("slide_x2").qpos = ball2_x_pos

    State.ball1_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball1_geom")
    State.ball2_geom_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball2_geom")

    State.ball1_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball1")
    State.ball2_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "ball2")

    State.left_wall_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "wall_left_geom")
    State.right_wall_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "wall_right_geom")
    State.balls_set = {State.ball1_geom_id, State.ball2_geom_id}

    return model, data


def reload(_: mj.MjModel, __: mj.MjData):
    State.reset()


def step(model: mj.MjModel, data: mj.MjData):
    if data.time - State.last_sim_time >= Config.PERIOD - 1e-9:
        State.record(model, data)
        State.last_sim_time = data.time

    if check_collision(data, State.balls_set) and not State.had_ball_collision:
        State.had_ball_collision = True
        print(f"Ball collision at {data.time:.4f}s")
        State.record(model, data, EventFlag.BALL_COLLISION)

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
    if collisions and State.had_wall_collision == False:
        print(f"Wall collision at {data.time:.4f}s ({', '.join(collisions)})\n")
        State.had_wall_collision = True
        return State.records

    return None


# run_mjc_model("data_gen/mj_models/collision.xml", init, step, reload)
# run_mjc_model_headless("coll-1", "data_gen/mj_models/collision.xml", init, step)

batch_run_mjc(
    "data_gen/mj_models/collision.xml",
    "data_gen/output/collision",
    init,
    step,
    max_episodes=500,
    batch_size=100,
    max_sim_time=2 * 60,  # 2 minutes max in simulation space
)
