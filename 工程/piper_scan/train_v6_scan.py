"""A single exact-budget on-policy pilot on the contour-slope parameter."""

import json
import platform
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .files import sha256, verify_manifest, write_json
from .ppo_params import PARAMS
from .rollout import rollout
from .v6_contact import CAP, V6, Plate, Scan


def residual_spec(base, name="ppo"):
    return dict(base, method=name, base_method=base["method"])


class MultiScan(gym.Env):
    """重置时按块重排训练倾角，并在滑动阶段收集门控诊断量。"""

    def __init__(self, rec, fixtures, base):
        self.rec, self.fixtures, self.base = rec, fixtures, base
        self.rng = np.random.default_rng(V6["seed"])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (70,), dtype=np.float32)
        self.i = 0
        self.visited = []
        self.slides = 0
        self.max_effect = 0.0
        self.force_cost = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.i % 4 == 0:
            self.block = self.rng.permutation(list(self.fixtures))
        angle = int(self.block[self.i % 4])
        gap = float(self.rng.uniform(0.00175, 0.00205))
        self.e = Scan(self.fixtures[angle], self.rec, **residual_spec(self.base))
        self.e.index = self.i
        self.i += 1
        self.visited.append([self.i - 1, angle, gap])
        return self.e.reset(options=dict(case=(1, gap, 0.003)))

    def step(self, action):
        e = self.e
        res = e.step(action)
        if res[-1]["phase"] == "slide":
            self.slides += 1
            if e.base_method == "schedule":
                reference = np.interp(
                    e.decision_obs[66] * CAP, [-0.05, 0.05], np.tan(np.deg2rad(e.slopes))
                )
            elif e.base_method == "online":
                reference = float(e.decision_obs[66]) * CAP
            else:
                reference = np.tan(np.deg2rad(e.fixed_angle))
            self.max_effect = max(self.max_effect, abs(e.slope - reference))
            self.force_cost.append([abs(e.fctrl - 1), abs(e.wrench[:3] @ e.f.true_normal - 1)])
        return res


class Monitor(BaseCallback):
    """逐拍记录动作、奖励和接触状态，逐采样批检查优势与回报的有限性。"""

    def __init__(self):
        super().__init__()
        self.raw = []
        self.updates = []
        self.contacts = 0
        self.native_slide = 0
        self.hard = []
        self.finite = True

    def _on_step(self):
        info = self.locals["infos"][0]
        self.raw.append(
            [
                self.num_timesteps,
                float(self.locals["actions"][0, 0]),
                float(self.locals["rewards"][0]),
            ]
        )
        if info["phase"] == "slide":
            self.contacts += info["native_contacts"]
            self.native_slide += info["native_count"]
        if info["guard"]:
            self.hard.append([self.num_timesteps, info["guard"]])
        self.finite &= bool(np.isfinite(self.raw[-1]).all())
        return self.finite and not self.hard and self.num_timesteps <= 24000

    def _on_rollout_end(self):
        buf = self.model.rollout_buffer
        self.finite &= bool(
            np.isfinite(buf.advantages).all() and np.isfinite(buf.returns).all()
        )
        log = {
            k: float(v)
            for k, v in self.model.logger.name_to_value.items()
            if k.startswith("train/") and np.isscalar(v)
        }
        self.updates.append(
            dict(
                step=self.num_timesteps,
                mean_reward=float(buf.rewards.mean()),
                previous_update=log,
            )
        )


def train(*, inputs, output, record):
    gate = json.loads((inputs / "matched_gate.json").read_text())
    base = json.loads((inputs / "strong_freeze.json").read_text())["strong"]
    if not gate["allow_ppo"] or verify_manifest(inputs / "scan_matched")["errors"]:
        raise RuntimeError("Pilot not eligible")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fixtures = {a: Plate(a) for a in V6["scan"]["tune_angles_deg"]}
    # Separate verified zero-residual episode, outside the optimization count.
    z = record("zero_check", fixtures[-12], dict(base=base, training_steps=0))
    r0 = rollout(fixtures[-12], z, base, 1.85)
    r1 = rollout(
        fixtures[-12], z, residual_spec(base), 1.85, lambda obs: np.zeros(1, np.float32)
    )
    equivalent = all(
        r0[k] == r1[k]
        for k in (
            "defect_mm",
            "force_rmse_true_N",
            "speed_rmse_mm_s",
            "ticks",
            "native",
            "stop",
        )
    )
    z.close("COMPLETE", dict(equivalent=equivalent, episodes=2))
    if not equivalent:
        raise RuntimeError("Zero residual identity")
    write_json(
        output / "training_freeze.json",
        dict(
            seed=V6["seed"],
            steps=[6000, 24000],
            base=base,
            params=PARAMS,
            gate_sha256=sha256(inputs / "matched_gate.json"),
            split="training tilts only",
            checkpoint_selection="fixed milestones, final available",
            six_k_gate="all training tilts, finite buffers and actor movement, positive public/true absolute force-error correlation, actual slope effect >0.01, sliding native contact >=90%, no guard and exact sample count. No independent test or extra seed.",
        ),
    )
    rec = record(
        "training",
        fixtures[-12],
        dict(
            plan=sha256(output / "training_freeze.json"),
            torch=torch.__version__,
            cpu=platform.processor(),
        ),
    )
    env = MultiScan(rec, fixtures, base)
    policy = PPO("MlpPolicy", env, seed=V6["seed"], verbose=0, **PARAMS)
    with torch.no_grad():
        policy.policy.action_net.weight.zero_()
        policy.policy.action_net.bias.zero_()
    initial = policy.policy.action_net.weight.detach().clone()
    cb = Monitor()
    begin = time.perf_counter()
    boundaries = []
    try:
        policy.save(rec.path / "checkpoint_0")
        for limit, budget in ((6000, 6000), (24000, 18000)):
            policy.learn(total_timesteps=budget, reset_num_timesteps=limit == 6000, callback=cb)
            step = policy.num_timesteps
            policy.save(rec.path / f"checkpoint_{step}")
            corr = (
                float(np.corrcoef(np.array(env.force_cost).T)[0, 1]) if env.slides > 1 else 0.0
            )
            change = float((policy.policy.action_net.weight - initial).abs().max().detach())
            checks = dict(
                exact=step == limit == len(cb.raw) == rec.controls,
                finite=cb.finite,
                changed=change > 1e-7,
                all_angles=len(set(v[1] for v in env.visited)) == 4,
                force_cost_alignment=corr > 0.0,
                contact=cb.contacts / max(cb.native_slide, 1) >= 0.90,
                effective=env.max_effect > 0.01,
                no_guards=not cb.hard,
            )
            row = dict(
                steps=step,
                checks=checks,
                force_error_correlation=corr,
                slide_controls=env.slides,
                actor_change=change,
                max_applied_slope_difference=env.max_effect,
                contact_fraction=cb.contacts / max(cb.native_slide, 1),
                total_epochs=policy._n_updates,
                wall_s=time.perf_counter() - begin,
                hard=cb.hard,
            )
            boundaries.append(row)
            write_json(rec.path / f"boundary_{step}.json", row)
            print(row, flush=True)
            if not all(checks.values()):
                break
        write_json(rec.path / "case_order.json", env.visited)
        write_json(rec.path / "updates.json", cb.updates)
        np.save(rec.path / "raw_policy_samples.npy", np.asarray(cb.raw))
        rec.close(
            "COMPLETE" if all(boundaries[-1]["checks"].values()) else "STOP",
            dict(
                episodes=len(rec.episodes),
                seed=V6["seed"],
                training_steps=policy.num_timesteps,
                boundaries=boundaries,
                wall_s=time.perf_counter() - begin,
            ),
        )
    except Exception as exc:
        rec.close("ERROR", dict(training_steps=policy.num_timesteps, error=repr(exc)))
        raise
