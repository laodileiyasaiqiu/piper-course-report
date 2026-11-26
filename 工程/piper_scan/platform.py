"""加载本地 MuJoCo Menagerie PiPER 六轴机械臂模型。"""

from __future__ import annotations

from importlib.metadata import version

import mujoco
import mujoco_menagerie as mm
import numpy as np


class PiperSim:
    """PiPER 基础仿真加载容器。"""

    MODEL_NAME = "agilex_piper"
    MENAGERIE_VERSION = "2026.9.0"
    MODEL_OID = "4f81f24a9aa3be3a2c0e68cf30efc75f7f44d455"

    def __init__(self) -> None:
        if version("mujoco-menagerie") != self.MENAGERIE_VERSION:
            raise RuntimeError(f"当前 mujoco-menagerie 版本与实验环境（{self.MENAGERIE_VERSION}）不一致。")
        self.robot = mm.get(self.MODEL_NAME)
        if self.robot.oid != self.MODEL_OID:
            raise RuntimeError("PiPER 模型标识与预期不符。")
        self.cache = mm.Cache()
        if self.cache.root is not None:
            raise RuntimeError("检测到环境变量 MENAGERIE_ROOT，请取消设置以使用工程自带模型缓存。")
        self.model_path = self.robot.path(self.cache)
        changed = self.cache.verify(self.robot)
        if changed:
            raise RuntimeError(f"本地模型缓存文件校验失败: {changed}")
        self.model = mm.load(self.MODEL_NAME, cache=self.cache)
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key < 0:
            raise RuntimeError("PiPER 模型缺少 home 初始姿态关键帧。")
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        mujoco.mj_forward(self.model, self.data)
        self.check_state()

    @property
    def provenance(self):
        return {
            "model": self.MODEL_NAME,
            "version": self.MENAGERIE_VERSION,
            "cache_path": str(self.model_path),
        }

    def check_state(self) -> None:
        for name in ("qpos", "qvel", "qacc", "ctrl", "act", "sensordata"):
            if not np.isfinite(getattr(self.data, name)).all():
                raise RuntimeError(f"MuJoCo 状态出现非有限值: {name}")
        if not np.isfinite(self.data.time) or np.any(self.data.warning.number):
            raise RuntimeError(f"仿真时间或求解状态异常: {self.data.warning.number}")
