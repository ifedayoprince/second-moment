import mujoco as mj
import numpy as np


def check_collision(data: mj.MjData, between: set[int]):
    for i in range(data.ncon):
        contact = data.contact[i]
        if set(contact.geom.astype(int).tolist()) == between:
            return True

    return False


def get_collisions(data: mj.MjData, between: list[list[set[int] | str]]):
    collisions: list[str] = []
    for i in range(data.ncon):
        contact = data.contact[i]
        for pair in between:
            if set(contact.geom.astype(int).tolist()) == pair[0]:
                collisions.append(str(pair[1]))

    return collisions if len(collisions) > 0 else False


def truncate(val, sf: int = 3):
    factor = 10**sf
    return np.trunc(np.asarray(val) * factor) / factor
