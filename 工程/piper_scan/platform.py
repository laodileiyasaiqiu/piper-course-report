"""Load and inspect the unchanged, versioned Menagerie PiPER scene."""

from __future__ import annotations

from importlib.metadata import version

import mujoco
import mujoco_menagerie as mm
import numpy as np


class PiperSim:
    """Small simulation container; no task-space or RL semantics are defined."""

    MODEL_NAME = "agilex_piper"
    MENAGERIE_VERSION = "2026.9.0"
    MODEL_OID = "4f81f24a9aa3be3a2c0e68cf30efc75f7f44d455"

    def __init__(self) -> None:
        if version("mujoco-menagerie") != self.MENAGERIE_VERSION:
            raise RuntimeError("Use the locked Menagerie 2026.9.0 environment.")
        self.robot = mm.get(self.MODEL_NAME)
        if self.robot.oid != self.MODEL_OID:
            raise RuntimeError("Unexpected PiPER model identity.")
        self.cache = mm.Cache()
        if self.cache.root is not None:
            raise RuntimeError("MENAGERIE_ROOT overrides the pinned asset; unset it.")
        self.model_path = self.robot.path(self.cache)
        changed = self.cache.verify(self.robot)
        if changed:
            raise RuntimeError(f"Menagerie cache verification failed: {changed}")
        self.model = mm.load(self.MODEL_NAME, cache=self.cache)
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key < 0:
            raise RuntimeError("The PiPER home keyframe is missing.")
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        mujoco.mj_forward(self.model, self.data)
        self.check_state()

    @property
    def provenance(self):
        return {
            "model": self.MODEL_NAME,
            "version": self.MENAGERIE_VERSION,
            "model_tree_oid": self.robot.oid,
            "cache_path": str(self.model_path),
        }

    def check_state(self) -> None:
        for name in ("qpos", "qvel", "qacc", "ctrl", "act", "sensordata"):
            if not np.isfinite(getattr(self.data, name)).all():
                raise RuntimeError(f"Non-finite MuJoCo state: {name}")
        if not np.isfinite(self.data.time) or np.any(self.data.warning.number):
            raise RuntimeError(f"Invalid time or MuJoCo warnings: {self.data.warning.number}")
