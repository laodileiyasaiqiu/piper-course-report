"""原生接触对分类与相邻几何体白名单。"""

import mujoco
import numpy as np

ALLOWED = "ALLOWED_CONTACT"
SELF = "SELF_COLLISION"
ENVIRONMENT = "ENVIRONMENT_COLLISION"
UNKNOWN = "UNKNOWN_CONTACT"


class CollisionChecker:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.names = [model.body(i).name for i in range(model.nbody)]
        self.allowed_adjacent = {frozenset(p) for p in config["allowed_adjacent_body_pairs"]}
        self.robot = np.flatnonzero(model.geom_bodyid != 0)
        self.obstacle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "reach_obstacle")
        self.floor = model.geom("floor").id
        first, second = [], []
        for offset, i in enumerate(self.robot):
            for j in self.robot[offset + 1 :]:
                pair = frozenset(
                    (self.names[model.geom_bodyid[i]], self.names[model.geom_bodyid[j]])
                )
                if len(pair) > 1 and pair not in self.allowed_adjacent:
                    first.append(i)
                    second.append(j)
        self.first, self.second = np.array(first, dtype=int), np.array(second, dtype=int)

    def classify(self, i, j, distance):
        m = self.model
        if not 0 <= i < m.ngeom or not 0 <= j < m.ngeom:
            return UNKNOWN
        a, b = self.names[m.geom_bodyid[i]], self.names[m.geom_bodyid[j]]
        pair = frozenset((a, b))
        if a == b and a != "world":
            return ALLOWED
        if pair in self.allowed_adjacent or (
            pair == {"base_link", "world"} and self.floor in (i, j)
        ):
            return ALLOWED
        if (
            pair == {"link7", "link8"}
            and distance >= -self.config["numerical_touch_tolerance_m"]
        ):
            return ALLOWED
        if "world" in pair:
            return ENVIRONMENT if self.floor in (i, j) or self.obstacle in (i, j) else UNKNOWN
        return SELF
