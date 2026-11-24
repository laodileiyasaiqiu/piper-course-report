"""倾斜平板、可观测几何、斜率调度与 V6 策略环境。"""

import json
from collections import deque

import gymnasium as gym
import mujoco as mj
import numpy as np

from .course_surface_wipe import Fixture
from .files import ROOT
from .surface_wipe_env import DT, WipeEnv

PROTOCOL = ROOT / "configs/course_contact_v6.json"
V6 = json.loads(PROTOCOL.read_text())
SCAN = V6["scan"]
CAP = np.tan(np.deg2rad(SCAN["slope_limit_deg"]))


class Rail:
    """Public horizontal scan coordinate; exposes no workpiece pose."""

    def __init__(self, arc):
        self.u, self.n0, self.basis, self.radius = arc.u, arc.n0, arc.basis, arc.radius
        self.apex = arc.apex
        self.origin = arc.apex + arc.radius * arc.n0
        self.length = SCAN["length_mm"] / 1000

    def frame(self, s):
        return self.origin + s * self.u, self.u, self.n0, 0.0

    def target(self, s, h):
        return self.origin + s * self.u + h * self.n0

    def project(self, p):
        return float((p - self.origin) @ self.u)


class Plate(Fixture):
    def __init__(self, angle=0.0, height_mm=0.0):
        self.angle_deg = angle
        self.height_mm = height_mm
        super().__init__()
        self.arc = Rail(self.arc)

    def add_workpiece(self, spec):
        a = np.deg2rad(self.angle_deg)
        arc = self.arc
        t = np.cos(a) * arc.u + np.sin(a) * arc.n0
        n = np.cos(a) * arc.n0 - np.sin(a) * arc.u
        self.true_normal = n
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, np.column_stack((t, arc.basis[:, 1], n)).ravel())
        center = arc.apex + self.height_mm * 0.001 * arc.n0 + 0.006 * t - 0.003 * n
        spec.worldbody.add_geom(
            name="reach_obstacle",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=center,
            quat=quat,
            size=[0.021, 0.012, 0.003],
            contype=1,
            conaffinity=1,
        )


class ScanLog:
    def __init__(self, rec, env):
        self.rec, self.env = rec, env

    def control(self, r):
        e = self.env
        r["obs"] = e.decision_obs
        r.update(
            slope=e.slope,
            slope_est=e.estimate,
            public_F=e.fctrl,
            requested_residual=e.request,
            oracle_audit_F=e.wrench[:3] @ e.f.true_normal,
            z_m=(e.plant.tcp - e.arc.origin) @ e.arc.n0,
        )
        r["reward"] = e.public_reward(r["phase"], r["guard"], r["timeout"])
        self.rec.control(r)

    def native(self, r):
        self.rec.native(r)

    def episode(self, r):
        self.rec.episode(r)


class Scan(WipeEnv):
    """在每次决策前构造 70 维观测，叠加有界斜率残差后执行一个控制拍。"""

    def __init__(
        self, f, rec, method, gain=0.006, angle=0.0, span=1.0, slopes=None, base_method=None
    ):
        super().__init__(
            f, ScanLog(rec, self), dict(gain=gain, feed=1.0), name=method, conventional=True
        )
        self.method, self.fixed_angle, self.span = method, angle, span
        self.scan_gain = gain
        self.slopes = slopes
        self.base_method = base_method or method
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (70,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.history_xz = deque(maxlen=512 if self.span > 2 else 120)
        self.samples = []
        self.fctrl = self.slope = self.estimate = self.request = 0.0
        self.release = 0.002
        return super().reset(seed=seed, options=options)

    def observation(self):
        return np.r_[
            super().observation(),
            self.estimate / CAP,
            self.fctrl,
            self.slope / CAP,
            self.request,
        ].astype(np.float32)

    def public_reward(self, phase, stop, timeout):
        value = 0.0
        if phase == "slide":
            value = (
                0.10 * (self.s - self.s_before) / (0.003 * DT)
                - ((self.fctrl - 1) / 0.15) ** 2
                - 0.25 * ((self.vel - 0.003) / 0.00075) ** 2
            )
        if stop or timeout:
            return value - 30
        if phase == "exit" and self.plant.ticks - self.exit_tick >= self.c["exit_ticks"]:
            value += 10
        return value

    def measure(self):
        super().measure()
        if self.phase() == "slide" and self.filtered > 0.20:
            z = (self.plant.tcp - self.arc.origin) @ self.arc.n0
            self.history_xz.append((self.s, z + self.filtered / 3000))
            xz = np.array(self.history_xz)
            subset = xz[xz[:, 0] >= self.s - 0.001 * self.span]
            if len(subset) >= 4 and np.ptp(subset[:, 0]) > 0.00030:
                x = subset[:, 0] - subset[:, 0].mean()
                m = np.dot(x, subset[:, 1] - subset[:, 1].mean()) / np.dot(x, x)
                self.estimate = float(np.clip(m, -CAP, CAP))
        normal = (self.arc.n0 - self.estimate * self.arc.u) / np.sqrt(1 + self.estimate**2)
        self.fctrl += 0.5 * (self.wrench[:3] @ normal - self.fctrl)

    def target(self, phase, knobs):
        if phase == "slide":
            base_rate = np.clip(knobs[0] * (self.filtered - 1), -0.008, 0.008)
            desired_rate = np.clip(
                knobs[0] * (self.fctrl - 1) + self.slope * self.speed, -0.008, 0.008
            )
            self.offset += DT * (desired_rate - base_rate)
        pos = super().target(phase, knobs)
        if phase == "exit":
            u = min(1.0, (self.plant.ticks + 1 - self.exit_tick) / self.c["exit_ticks"])
            self.offset = (1 - u) * self.exit_initial[0] + u * self.release
            pos = self.arc.target(self.plan + self.lead, self.offset)
        return pos

    def step(self, action):
        self.decision_obs = self.observation().copy()
        self.request = float(np.asarray(action).ravel()[0])
        base = (
            self.estimate
            if self.base_method == "online"
            else np.tan(np.deg2rad(self.fixed_angle))
        )
        if self.base_method == "schedule":
            base = np.interp(self.estimate, [-0.05, 0.05], np.tan(np.deg2rad(self.slopes)))
        if self.base_method == "oracle":
            base = np.tan(np.deg2rad(self.f.angle_deg))
        self.slope = float(
            np.clip(
                base + self.request * (CAP - base if self.request >= 0 else CAP + base),
                -CAP,
                CAP,
            )
        )
        phase = self.phase()
        self.s_before = self.s
        # summary() executes in the base step at release, after the sliding samples have been collected.
        obs, _, done, trunc, info = super().step(np.zeros(2))
        reward = self.public_reward(phase, info["guard"], trunc)
        if phase == "slide":
            force = float(self.wrench[:3] @ self.f.true_normal)
            self.samples.append((self.s, force, self.vel, self.slope, self.estimate))
            if self.exit_tick is not None:
                self.release = min(
                    0.003, (self.plant.tcp - self.arc.origin) @ self.arc.n0 + self.gap
                )
        return obs, float(reward), done, trunc, info

    def summary(self, done, stop):
        row = super().summary(done, stop)
        x = np.array(self.samples).reshape(-1, 5)
        bins = np.clip(np.floor(x[:, 0] / self.arc.length * 24).astype(int), 0, 23)
        bad = 0
        for i in range(24):
            b = x[bins == i]
            bad += int(
                not len(b)
                or np.mean(abs(b[:, 1] - 1)) > 0.15
                or abs(b[:, 2].mean() - 0.003) > 0.00075
            )
        qualified = bool(
            done
            and len(set(bins)) == 24
            and row["native_contact_fraction"] >= 0.98
            and row["longest_off_s"] <= 0.06
        )
        row.update(
            success=qualified,
            angle_deg=self.f.angle_deg,
            method=self.method,
            gain=self.scan_gain,
            fixed_angle=self.fixed_angle,
            span=self.span,
            bins24=len(set(bins)),
            defect_mm=0.5 * bad if not stop and done else 12.0,
            force_rmse_true_N=float(np.sqrt(np.mean((x[:, 1] - 1) ** 2))) if len(x) else 1.0,
            estimate_prehalf_deg=float(
                np.rad2deg(np.arctan(np.median(x[(x[:, 0] > 0.003) & (x[:, 0] < 0.006), 4])))
            )
            if np.any((x[:, 0] > 0.003) & (x[:, 0] < 0.006))
            else 0.0,
            mean_slope=float(x[:, 3].mean()) if len(x) else 0.0,
            peak_speed_error_mm_s=float(1000 * np.max(abs(x[:, 2] - 0.003))) if len(x) else 3.0,
        )
        return row
