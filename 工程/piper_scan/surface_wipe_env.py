"""Causal 50 Hz force/velocity control on the instrumented PiPER workpiece."""

from collections import deque

import gymnasium as gym
import numpy as np

from .course_surface_wipe import GuardStop, Plant

DT = 0.020
DEFAULT_BASE = {"gain": 0.006, "feed": 1.0}
DEVELOPMENT = [
    (d, gap, speed) for d in (1, -1) for gap, speed in ((0.0017, 0.0027), (0.0023, 0.0033))
]
HELD_OUT = [
    (d, g, v)
    for d in (1, -1)
    for g in (0.0018, 0.0020, 0.0022)
    for v in (0.00276, 0.00294, 0.00306, 0.00324)
]


def segment_index(s, length):
    return int(np.clip(np.floor(5 * s / length), 0, 4))


def normal_control(spec, direction, s, length, force, df, speed_ratio, latch):
    index = segment_index(s, length)
    gain, feed = spec["gain"], spec["feed"]
    if "zones" in spec:
        gain, feed = spec["zones"][str(direction)][index]
    strength = spec.get("adaptive", 0.0)
    if strength and latch:
        error = force - 1
        trend = np.clip(np.sign(error) * df / 1.5, -1, 1)
        gain *= 1 + 0.7 * strength * trend
        feed += strength * (
            0.18 * np.clip(1 - speed_ratio, -0.7, 0.7)
            - 0.35 * min(abs(error), 0.5) * max(trend, 0)
        )
    return gain, feed


class WipeEnv(gym.Env):
    enable_establish_normal_action = False

    def __init__(self, fixture, record, spec, *, cases=None, name="policy", conventional=False):
        self.f, self.rec, self.spec = fixture, record, spec
        self.c, self.arc = fixture.c, fixture.arc
        self.cases, self.name = cases, name
        self.conventional = conventional
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (66,), dtype=np.float32)
        self.index = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "case" in options:
            case = options["case"]
        elif self.cases:
            case = self.cases[self.index % len(self.cases)]
        else:
            case = (
                int(self.np_random.choice([-1, 1])),
                self.np_random.uniform(0.0016, 0.0024),
                self.np_random.uniform(0.0027, 0.0033),
            )
        self.direction, self.gap, self.speed = int(case[0]), float(case[1]), float(case[2])
        self.start = 0.0 if self.direction == 1 else self.arc.length
        self.end = self.arc.length - self.start
        self.plan = self.start
        self.offset = self.gap
        self.integral = self.lead = 0.0
        self.exit_tick = None
        self.exit_initial = (0.0, 0.0)
        self.plant = Plant(self.f, self.f.pose(self.start, self.gap), self.rec, self.index)
        self.index += 1
        self.s = self.arc.project(self.plant.tcp)
        self.vel = self.normal_vel = self.force = self.df = self.filtered = 0.0
        self.smooth_v = 0.0
        self.last_pos = self.plant.tcp
        self.wrench = self.plant.wrench()
        self.tangent_F = 0.0
        self.latch = False
        self.last_knobs = np.array([0.006, 1.0])
        self.base = self.last_knobs.copy()
        self.history = deque(maxlen=5)
        self.history.extend([self.sample()] * 5)
        self.trace = []
        self.slide_contacts = []
        self.ended = False
        return self.observation(), {}

    def phase(self):
        tick = self.plant.ticks
        settle = self.c["settle_ticks"]
        approach = settle + self.c["approach_ticks"]
        if tick < settle:
            return "settle"
        if tick < approach:
            return "approach"
        if tick < approach + self.c["establish_ticks"]:
            return "establish"
        return "slide" if self.exit_tick is None else "exit"

    def sample(self):
        return [
            self.force,
            self.tangent_F,
            self.vel * self.direction / 0.005,
            self.normal_vel / 0.005,
            self.df / 5,
            self.wrench[3:] @ self.arc.u / 0.1,
            self.wrench[3:] @ self.arc.n0 / 0.1,
        ]

    def public_base(self):
        if self.phase() != "slide":
            return np.array([0.006, 1.0])
        raw = normal_control(
            self.spec,
            self.direction,
            self.s,
            self.arc.length,
            self.filtered,
            self.df,
            self.vel * self.direction / self.speed,
            self.latch,
        )
        return np.clip(
            raw,
            [self.c["gain_bounds_m_s_N"][0], self.c["feed_multiplier_bounds"][0]],
            [self.c["gain_bounds_m_s_N"][1], self.c["feed_multiplier_bounds"][1]],
        )

    def observation(self):
        _, t, n, curv = self.arc.frame(self.s)
        self.base = self.public_base()
        feature = np.r_[
            np.asarray(self.history).reshape(-1),
            self.plant.d.qpos[:6],
            self.plant.d.qvel[:6],
            self.direction,
            self.speed / 0.005,
            self.s / self.arc.length,
            (self.plan - self.s) / 0.003,
            self.offset / 0.005,
            self.integral / 0.003,
            self.lead / 0.003,
            self.filtered,
            float(self.latch),
            curv / 50,
            t @ self.arc.n0,
            n @ self.arc.n0,
            self.base[0] / 0.010,
            self.base[1],
            self.last_knobs[0] / 0.010,
            self.last_knobs[1],
            ("settle", "approach", "establish", "slide", "exit").index(self.phase()) / 4,
            (self.c["max_ticks"] - self.plant.ticks) / self.c["max_ticks"],
            self.smooth_v / 0.005,
        ]
        if feature.shape != (66,) or not np.isfinite(feature).all():
            raise RuntimeError("Invalid causal observation")
        return feature.astype(np.float32)

    def target(self, phase, knobs):
        tick = self.plant.ticks
        if phase == "settle":
            return self.arc.target(self.start, self.gap)
        if phase == "approach":
            u = (tick + 1 - self.c["settle_ticks"]) / self.c["approach_ticks"]
            self.offset = self.gap * (1 - u)
        elif phase in ("establish", "slide"):
            error = self.c["target_N"] - self.filtered
            rate = np.clip(
                knobs[0] * error,
                -self.c["max_normal_speed_m_s"],
                self.c["max_normal_speed_m_s"],
            )
            self.offset = float(np.clip(self.offset - DT * rate, *self.c["normal_offset_m"]))
            planned_velocity = 0.0
            if phase == "slide":
                distance = min(abs(self.end - self.plan), self.speed * knobs[1] * DT)
                self.plan += self.direction * distance
                planned_velocity = self.direction * distance / DT
            discrepancy = self.plan - self.s
            self.integral = float(
                np.clip(self.integral + DT * 1.6 * discrepancy, -0.003, 0.003)
            )
            damping = self.c["tangent_damping_s"] * (planned_velocity - self.smooth_v)
            self.lead = float(
                np.clip(0.8 * discrepancy + self.integral + damping, -0.003, 0.003)
            )
        else:
            u = min(1.0, (tick + 1 - self.exit_tick) / self.c["exit_ticks"])
            h0, lead0 = self.exit_initial
            self.offset = (1 - u) * h0 + u * self.gap
            self.lead = (1 - u) * lead0
        return self.arc.target(self.plan + self.lead, self.offset)

    def measure(self):
        p = self.plant.tcp
        new_s = self.arc.project(p)
        _, t, n, _ = self.arc.frame(new_s)
        self.vel = (new_s - self.s) / DT
        self.smooth_v += 0.30 * (self.vel - self.smooth_v)
        self.normal_vel = (p - self.last_pos) @ n / DT
        self.s, self.last_pos = new_s, p
        self.wrench = self.plant.mean_wrench.copy()
        self.force = float(self.wrench[:3] @ n)
        self.tangent_F = float(self.wrench[:3] @ t)
        updated = 0.5 * (self.filtered + self.force)
        self.df = 0.5 * self.df + 0.5 * (updated - self.filtered) / DT
        self.filtered = updated
        err = abs(self.filtered - self.c["target_N"])
        self.latch = err > (0.025 if self.latch else 0.055)
        self.history.append(self.sample())

    def step(self, action):
        if self.ended:
            raise RuntimeError("Reset before stepping after an episode")
        action = np.asarray(action, dtype=float)
        if (
            action.shape != (2,)
            or not np.isfinite(action).all()
            or np.max(np.abs(action)) > 1.00001
        ):
            raise ValueError("Invalid action")
        phase = self.phase()
        before = self.observation()
        base = self.base.copy()
        low = np.array([self.c["gain_bounds_m_s_N"][0], self.c["feed_multiplier_bounds"][0]])
        high = np.array([self.c["gain_bounds_m_s_N"][1], self.c["feed_multiplier_bounds"][1]])
        # A residual of zero reproduces the base. Both directions reach the identical feasible box.
        delta = np.where(action >= 0, high - base, base - low) * action
        knobs = (
            np.clip(base + delta, low, high)
            if phase == "slide" and not self.conventional
            else base
        )
        if (
            phase == "establish"
            and self.enable_establish_normal_action
            and not self.conventional
        ):
            knobs = np.array([np.clip(base[0] + delta[0], low[0], high[0]), base[1]])
        old_s = self.s
        pos = self.target(phase, knobs)
        stop = ""
        try:
            self.plant.advance(pos)
        except GuardStop as exc:
            stop = str(exc)
        self.measure()
        done = False
        if (
            phase == "slide"
            and abs(self.end - self.plan) < 1e-9
            and self.direction * (self.end - self.s) <= 0.00020
        ):
            self.exit_tick = self.plant.ticks
            self.exit_initial = (self.offset, self.lead)
        if phase == "exit" and self.plant.ticks - self.exit_tick >= self.c["exit_ticks"]:
            done = self.force < 0.15
            if not done:
                stop = "exit_load"
        timeout = self.plant.ticks >= self.c["max_ticks"] and not done and not stop
        progress = self.direction * (self.s - old_s)
        reward = 0.0
        if phase == "slide":
            # Millimetre-scale progress is paid once by net displacement; force and speed remain separate costs.
            reward = (
                0.15 * progress / (self.speed * DT)
                - ((self.force - self.c["target_N"]) / 0.15) ** 2
                - 0.35 * ((self.direction * self.vel - self.speed) / 0.001) ** 2
                - 0.02 * np.sum(((knobs - self.last_knobs) / (high - low)) ** 2)
            )
        if done:
            reward += 12.0
        if stop or timeout:
            reward -= 30.0
        self.last_knobs = knobs.copy()
        row = dict(
            episode=self.plant.episode,
            tick=self.plant.ticks,
            phase=phase,
            case=[self.direction, self.gap, self.speed],
            obs=before,
            base=base,
            action=action,
            applied=knobs,
            s_m=self.s,
            s_plan_m=self.plan,
            offset_m=self.offset,
            lead_m=self.lead,
            Fn_N=self.force,
            filtered_N=self.filtered,
            df_N_s=self.df,
            vt_m_s=self.direction * self.vel,
            vn_m_s=self.normal_vel,
            wrench=self.wrench,
            actual_contact_audit=self.plant.contact,
            limited_total=self.plant.limited,
            actuator_sat_total=self.plant.saturation,
            cmd=self.plant.qcmd[:6],
            target=pos,
            tcp=self.plant.tcp,
            reward=reward,
            guard=stop,
            timeout=timeout,
        )
        self.rec.control(row)
        if phase == "slide":
            self.trace.append(
                [
                    self.s,
                    self.force,
                    self.direction * self.vel,
                    float(self.plant.contact),
                    knobs[0],
                    knobs[1],
                ]
            )
            self.slide_contacts.extend(self.plant.native_contacts)
        self.ended = bool(done or stop or timeout)
        info = dict(
            phase=phase,
            guard=stop,
            delta=(knobs - base).tolist(),
            native_contacts=sum(self.plant.native_contacts),
            native_count=len(self.plant.native_contacts),
            direction=self.direction,
        )
        if self.ended:
            info["summary"] = self.summary(done, stop or ("timeout" if timeout else ""))
            self.rec.episode(info["summary"])
        return self.observation(), float(reward), bool(done or stop), bool(timeout), info

    def summary(self, done, stop):
        tr = np.array(self.trace, dtype=float).reshape(-1, 6)
        target = self.c["target_N"]
        bins = np.clip((tr[:, 0] / self.arc.length * 20).astype(int), 0, 19)
        mse = [
            np.mean((tr[bins == j, 1] - target) ** 2) if np.any(bins == j) else target**2
            for j in range(20)
        ]
        zones = []
        touched = np.asarray(self.slide_contacts, dtype=bool)
        breaks = np.flatnonzero(np.r_[True, touched, True])
        longest_off = int(np.max(np.diff(breaks) - 1)) if touched.size else 0
        for j in range(5):
            region = tr[bins // 4 == j]
            zones.append(
                [
                    float(np.mean((region[:, 1] - target) ** 2)),
                    float(np.mean((region[:, 2] - self.speed) ** 2)),
                ]
                if len(region)
                else [1.0, self.speed**2]
            )
        fraction = float(np.mean(touched)) if touched.size else 0.0
        longest_gap = longest_off * self.f.model.opt.timestep
        qualified = (
            done
            and len(set(bins)) == 20
            and fraction >= self.c["contact_fraction_min"]
            and longest_gap <= self.c["contact_gap_max_s"]
        )
        return dict(
            episode=self.plant.episode,
            controller=self.name,
            case=[self.direction, self.gap, self.speed],
            success=bool(qualified),
            endpoint_complete=bool(done),
            stop=stop,
            ticks=self.plant.ticks,
            native=self.plant.native,
            slide_ticks=len(tr),
            coverage_bins=len(set(bins)),
            J_F_N=float(np.sqrt(np.mean(mse))),
            zone_mse=zones,
            speed_rmse_mm_s=float(1000 * np.sqrt(np.mean((tr[:, 2] - self.speed) ** 2)))
            if len(tr)
            else 1000 * self.speed,
            force_rmse_N=float(np.sqrt(np.mean((tr[:, 1] - target) ** 2)))
            if len(tr)
            else target,
            contact_loss_ticks=int(np.sum(tr[:, 3] == 0)),
            native_contact_fraction=fraction,
            longest_off_s=longest_gap,
            peak_N=self.plant.peak,
            penetration_mm=1000 * self.plant.penetration,
            limited=self.plant.limited,
            actuator_sat=self.plant.saturation,
        )
