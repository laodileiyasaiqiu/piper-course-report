"""探针、工件、传统导纳控制的执行层及原生步安全保护。"""

import json

import mink
import mujoco as mj
import numpy as np

from .collision import ALLOWED, CollisionChecker
from .files import CONFIG, load_config
from .platform import PiperSim


class GuardStop(RuntimeError):
    pass


class Arc:
    def __init__(self, config, apex, rotation):
        self.u, self.n0 = rotation[:, 1], -rotation[:, 2]
        self.basis = np.column_stack((self.u, rotation[:, 0], self.n0))
        self.apex = apex
        self.a, _, self.c = config["ellipsoid_axes_m"]
        self.radius = config["ball_radius_m"]
        self.length = config["arc_m"]
        angles = np.linspace(-1.1, 1.1, 4097)
        speed = np.hypot(self.a * np.cos(angles), self.c * np.sin(angles))
        arc = np.r_[0.0, np.cumsum((speed[1:] + speed[:-1]) * np.diff(angles) / 2)]
        self.s = arc - arc[len(angles) // 2] + self.length / 2
        self.angle = angles
        self.x_center = self.a * np.sin(angles) + self.radius * self.c * np.sin(angles) / speed

    def frame(self, s):
        theta = np.interp(s, self.s, self.angle)
        sn, cs = np.sin(theta), np.cos(theta)
        scale = np.hypot(self.a * cs, self.c * sn)
        normal = (self.c * sn * self.u + self.a * cs * self.n0) / scale
        tangent = (self.a * cs * self.u - self.c * sn * self.n0) / scale
        surface = self.apex + self.a * sn * self.u + self.c * (cs - 1) * self.n0
        curvature = self.a * self.c / scale**3
        return surface + self.radius * normal, tangent, normal, curvature

    def target(self, s, height):
        center, _, normal, _ = self.frame(s)
        return center + height * normal

    def project(self, position):
        s = np.interp((position - self.apex) @ self.u, self.x_center, self.s)
        center, tangent, _, curvature = self.frame(s)
        return float(s + (position - center) @ tangent / (1 + self.radius * curvature))


class DistanceGuard:
    """Skip exact distance calls only with a positive rigid-motion lower bound."""

    def __init__(self, checker, ball, work):
        self.base = checker
        m = checker.model
        moving = checker.robot
        floor_set = [i for i in moving if checker.names[m.geom_bodyid[i]] != "base_link"]
        work_set = [i for i in moving if i != ball]
        self.a = np.r_[checker.first, floor_set, work_set].astype(int)
        self.b = np.r_[
            checker.second, np.full(len(floor_set), checker.floor), np.full(len(work_set), work)
        ].astype(int)
        self.floor = self.b == checker.floor
        self.origin = None

    def update(self, d):
        m = self.base.model
        self.origin = d.geom_xpos.copy()
        self.orientation = d.geom_xmat.copy()
        a, b = self.a, self.b
        gap = (
            np.linalg.norm(self.origin[a] - self.origin[b], axis=1)
            - m.geom_rbound[a]
            - m.geom_rbound[b]
        )
        gap[self.floor] = self.origin[a[self.floor], 2] - m.geom_rbound[a[self.floor]]
        # A positive sphere gap itself certifies separation. Refine near pairs with the same MuJoCo query.
        for j in np.flatnonzero(gap < 0.010):
            gap[j] = mj.mj_geomDistance(m, d, int(a[j]), int(b[j]), 0.05, None)
        self.clearance = gap

    def forbidden(self, d, expected):
        base = self.base
        for c in d.contact[: d.ncon]:
            i, j = int(c.geom1), int(c.geom2)
            if {i, j} != expected and (
                i < 0 or j < 0 or (c.dist <= 0 and base.classify(i, j, c.dist) != ALLOWED)
            ):
                return [[i, j, "native_contact"]]
        if self.origin is None:
            self.update(d)
        # ||R-R0||_2 = ||R-R0||_F / sqrt(2) for 3D rotations.
        movement = np.linalg.norm(
            d.geom_xpos - self.origin, axis=1
        ) + base.model.geom_rbound * np.linalg.norm(
            d.geom_xmat - self.orientation, axis=1
        ) / np.sqrt(2.0)
        if movement.max() > 0.004:
            self.update(d)
            movement.fill(0)
        for j in np.flatnonzero(self.clearance - movement[self.a] - movement[self.b] <= 0.0001):
            a, b = int(self.a[j]), int(self.b[j])
            gap = mj.mj_geomDistance(base.model, d, a, b, 0.05, None)
            if gap <= 0 and base.classify(a, b, gap) != ALLOWED:
                return [[a, b, base.classify(a, b, gap)]]
        return []


class Fixture:
    def __init__(self):
        self.c = c = json.loads(CONFIG.read_text(encoding="utf-8"))
        sim = PiperSim()
        self.provenance = sim.provenance
        self.anchor = np.r_[c["anchor_arm_rad"], c["finger_m"], -c["finger_m"]]
        sim.data.qpos[:] = self.anchor
        mj.mj_forward(sim.model, sim.data)
        flange = sim.data.body("link6")
        self.rotation = flange.xmat.reshape(3, 3).copy()
        center = flange.xpos + c["probe_length_m"] * self.rotation[:, 2]
        self.arc = Arc(c, center + c["ball_radius_m"] * self.rotation[:, 2], self.rotation)
        spec = mj.MjSpec.from_file(str(sim.model_path / "scene.xml"))
        wrist = spec.body("link6").add_body(name="wipe_wrist")
        wrist.add_geom(
            name="wipe_shank",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, 0, 0.110, 0, 0, c["probe_length_m"] - 0.004],
            size=[0.002] * 3,
            mass=0.005,
            contype=1,
            conaffinity=1,
        )
        wrist.add_geom(
            name="wipe_ball",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[0, 0, c["probe_length_m"]],
            size=[c["ball_radius_m"]] * 3,
            mass=0.002,
            contype=1,
            conaffinity=1,
        )
        wrist.add_site(name="wipe_center", pos=[0, 0, c["probe_length_m"]], size=[0.001] * 3)
        wrist.add_site(name="wipe_wrench", pos=[0, 0, 0], size=[0.001] * 3)
        for name, kind in (
            ("wipe_F", mj.mjtSensor.mjSENS_FORCE),
            ("wipe_M", mj.mjtSensor.mjSENS_TORQUE),
        ):
            spec.add_sensor(
                name=name, type=kind, objtype=mj.mjtObj.mjOBJ_SITE, objname="wipe_wrench"
            )
        self.add_workpiece(spec)
        spec.add_pair(
            name="wipe_interface",
            geomname1="wipe_ball",
            geomname2="reach_obstacle",
            condim=3,
            margin=0.0,
            gap=0.0,
            friction=[1.0, 1.0, 0.005, 0.0001, 0.0001],
            solref=c["pad_pair_solref"],
            solimp=c["pad_pair_solimp"],
        )
        self.model = m = spec.compile()
        for attr in ("jnt_range", "actuator_ctrlrange", "actuator_gainprm", "actuator_biasprm"):
            if not np.array_equal(getattr(m, attr), getattr(sim.model, attr)):
                raise ValueError(f"Original servos changed: {attr}")
        if m.opt.timestep * c["native_steps"] != c["control_s"]:
            raise ValueError("Control clock mismatch")
        collision = load_config()["collision"]
        collision["allowed_adjacent_body_pairs"] += [
            ["wipe_wrist", n] for n in ("link6", "link7", "link8")
        ]
        self.checker = CollisionChecker(m, collision)
        self.ball = m.geom("wipe_ball").id
        self.work = m.geom("reach_obstacle").id
        self.site = m.site("wipe_center").id
        self.sensor = m.site("wipe_wrench").id
        self.ids = {self.ball, self.work}
        self.distance_guard = DistanceGuard(self.checker, self.ball, self.work)
        self.cfg = mink.Configuration(m)
        self.task = mink.FrameTask(
            "wipe_center", "site", position_cost=1.0, orientation_cost=0.25, lm_damping=1e-6
        )
        self.limits = [
            mink.ConfigurationLimit(m),
            mink.VelocityLimit(m, {f"joint{i}": 1.0 for i in range(1, 7)}),
        ]
        self.frozen = [mink.DofFreezingTask(m, dof_indices=[6, 7])]
        self.low = np.maximum(
            m.jnt_range[:6, 0] + c["joint_margin_rad"], m.actuator_ctrlrange[:6, 0]
        )
        self.high = np.minimum(
            m.jnt_range[:6, 1] - c["joint_margin_rad"], m.actuator_ctrlrange[:6, 1]
        )
        self.pose_cache = {}

    def add_workpiece(self, spec):
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, self.arc.basis.flatten())
        spec.worldbody.add_geom(
            name="reach_obstacle",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=self.arc.apex - self.arc.c * self.arc.n0,
            quat=quat,
            size=self.c["ellipsoid_axes_m"],
            contype=1,
            conaffinity=1,
        )

    def solve(self, previous, target):
        self.cfg.update(previous)
        goal = mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(self.rotation), target
        )
        self.task.set_target(goal)
        dq = mink.solve_ik(
            self.cfg,
            [self.task],
            self.c["control_s"],
            "daqp",
            damping=1e-6,
            limits=self.limits,
            constraints=self.frozen,
        )
        result = self.cfg.integrate(dq, self.c["control_s"])
        cap = self.c["max_dq_rad"]
        requested = result[:6].copy()
        result[:6] = np.clip(
            requested,
            np.maximum(self.low, previous[:6] - cap),
            np.minimum(self.high, previous[:6] + cap),
        )
        result[6:] = self.anchor[6:]
        if not np.isfinite(result).all():
            raise GuardStop("nonfinite_ik")
        return result, bool(np.max(np.abs(result[:6] - requested)) > 1e-9)

    def pose(self, s, height):
        key = (float(s), float(height))
        if key in self.pose_cache:
            return self.pose_cache[key].copy()
        desired = self.arc.target(s, height)
        q = self.anchor.copy()
        for _ in range(60):
            q, _ = self.solve(q, desired)
            self.cfg.update(q)
            if np.linalg.norm(self.cfg.data.site_xpos[self.site] - desired) < 2e-7:
                self.pose_cache[key] = q.copy()
                return q
        raise GuardStop("static_ik_tolerance")

    def inspect(self, d):
        bad = self.distance_guard.forbidden(d, self.ids)
        peak, penetration, count = 0.0, 0.0, 0
        for idx, contact in enumerate(d.contact[: d.ncon]):
            if {int(contact.geom1), int(contact.geom2)} == self.ids:
                value = np.zeros(6)
                mj.mj_contactForce(self.model, d, idx, value)
                peak += np.linalg.norm(value[:3])
                penetration = max(penetration, -float(contact.dist))
                count += 1
        return bad, float(peak), penetration, count


NATIVE_FIELDS = (
    [
        "episode",
        "tick",
        "substep",
        "time_s",
        "contact_pairs",
        "contact_force_N",
        "penetration_m",
    ]
    + [f"q{i}" for i in range(8)]
    + [f"v{i}" for i in range(8)]
    + [f"sent{i}" for i in range(7)]
    + [f"actuator_Nm_or_N_{i}" for i in range(7)]
    + ["tcp_x", "tcp_y", "tcp_z", "Fx", "Fy", "Fz", "Mx", "My", "Mz"]
)


class Plant:
    def __init__(self, fixture, q, writer, episode):
        self.f = fixture
        self.d = d = mj.MjData(fixture.model)
        self.qcmd = q.copy()
        d.qpos[:] = q
        d.ctrl[:] = np.r_[q[:6], q[6]]
        mj.mj_forward(fixture.model, d)
        self.writer, self.episode = writer, episode
        self.ticks = self.native = self.limited = self.saturation = 0
        self.peak = self.penetration = 0.0
        self.contact = False
        self.bad = []
        self.tare = self.raw_world().copy()
        self.mean_wrench = np.zeros(6)
        self.native_contacts = []
        self.prev_cmd = self.qcmd.copy()

    @property
    def tcp(self):
        return self.d.site_xpos[self.f.site].copy()

    def raw_world(self):
        rot = self.d.site_xmat[self.f.sensor].reshape(3, 3)
        return np.r_[rot @ self.d.sensordata[:3], rot @ self.d.sensordata[3:6]]

    def wrench(self):
        # MuJoCo reports parent-on-child wrench. External loading is its negative after tare.
        return self.tare - self.raw_world()

    def advance(self, target):
        f, d = self.f, self.d
        self.prev_cmd = self.qcmd.copy()
        self.qcmd, clipped = f.solve(self.qcmd, target)
        self.limited += int(clipped)
        d.ctrl[:6] = self.qcmd[:6]
        rows = []
        loads = []
        self.native_contacts = []
        self.ticks += 1
        try:
            for sub in range(f.c["native_steps"]):
                old = d.time
                mj.mj_step(f.model, d)
                self.native += 1
                mj.mj_forward(f.model, d)
                bad, force, pen, n = f.inspect(d)
                self.contact = n > 0
                self.native_contacts.append(self.contact)
                loads.append(self.wrench())
                self.peak = max(self.peak, force)
                self.penetration = max(self.penetration, pen)
                sat = f.model.actuator_forcelimited.astype(bool)
                limits = f.model.actuator_forcerange
                self.saturation += int(
                    np.any(
                        sat
                        & (
                            (d.actuator_force <= limits[:, 0] + 1e-8)
                            | (d.actuator_force >= limits[:, 1] - 1e-8)
                        )
                    )
                )
                rows.append(
                    np.r_[
                        self.episode,
                        self.ticks,
                        sub + 1,
                        d.time,
                        n,
                        force,
                        pen,
                        d.qpos,
                        d.qvel,
                        d.ctrl,
                        d.actuator_force,
                        self.tcp,
                        d.sensordata[:6],
                    ]
                )
                if bad:
                    self.bad = bad
                    raise GuardStop(f"forbidden_geometry {bad}")
                if (
                    force >= f.c["guard_force_N"]
                    or np.linalg.norm(loads[-1][:3]) >= f.c["guard_force_N"]
                ):
                    raise GuardStop("hard_force")
                if pen >= f.c["guard_penetration_m"]:
                    raise GuardStop("hard_penetration")
                if (
                    not np.isfinite(rows[-1]).all()
                    or d.time <= old
                    or np.any(d.warning.number)
                    or np.any(d.qpos[:6] < f.model.jnt_range[:6, 0])
                    or np.any(d.qpos[:6] > f.model.jnt_range[:6, 1])
                ):
                    raise GuardStop("state_or_joint_limit")
        finally:
            if rows:
                self.mean_wrench = np.mean(loads, axis=0)
                self.writer.native(rows)
