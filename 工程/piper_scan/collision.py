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
        self.policy = {
            "allowed_adjacent_body_pairs": config["allowed_adjacent_body_pairs"],
            "static_mount": ["base_link", "world/floor"],
            "finger_contact": "only shallow nominal touching",
            "official_masks": [
                {
                    "geom": i,
                    "name": model.geom(i).name,
                    "body": self.names[model.geom_bodyid[i]],
                    "type": mujoco.mjtGeom(int(model.geom_type[i])).name,
                    "contype": int(model.geom_contype[i]),
                    "conaffinity": int(model.geom_conaffinity[i]),
                }
                for i in range(model.ngeom)
            ],
            "official_exclusions": [
                [self.names[int(s) >> 16], self.names[int(s) & 65535]]
                for s in model.exclude_signature
            ],
            "explicit_contact_pairs": [
                [int(model.pair_geom1[i]), int(model.pair_geom2[i])] for i in range(model.npair)
            ],
            "disableflags": int(model.opt.disableflags),
            "enableflags": int(model.opt.enableflags),
            "independent_pairs": len(first),
            "independent_geometry_queries": "original visual convex hulls plus original collision primitives; no added robot proxy geoms",
            "adjacency_limitation": "Listed connected-body pairs are allowed connection envelopes, as in the original parent filter; internal adjacent-link deformation is not assessed.",
        }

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
