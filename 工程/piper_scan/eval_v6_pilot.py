"""Frozen finite checkpoint evaluations and training-only distillation of the learned correction."""

import json
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from .files import sha256, verify_manifest, write_json
from .rollout import rollout, spec
from .train_v6_scan import residual_spec
from .v6_contact import V6, Plate


def zone(obs):
    return int(np.clip(np.floor(4 * obs[49]), 0, 3))


def evaluate(*, output, record):
    tr = output / "training"
    result = json.loads((tr / "result.json").read_text())
    if verify_manifest(tr)["errors"] or result["status"] not in ("COMPLETE", "STOP"):
        raise ValueError("Unsealed checkpoint or incomplete training")
    # Never use a safety-stopped policy for fresh rollouts.
    if result["boundaries"][-1]["hard"]:
        raise RuntimeError(
            "Safety termination: analyze the sealed trace before further rollouts"
        )
    torch.set_num_threads(1)
    steps = [r["steps"] for r in result["boundaries"] if r["steps"] > 0]
    models = {s: PPO.load(tr / f"checkpoint_{s}.zip", device="cpu") for s in steps}
    winners = json.loads((output / "strong_freeze.json").read_text())
    base = winners["strong"]
    testing = json.loads((output / "strong_tune_plan.json").read_text())[
        "paired_pilot_development"
    ]
    write_json(
        output / "pilot_eval_freeze.json",
        dict(
            panel=testing,
            controllers=winners,
            steps=steps,
            checkpoint_sha256={str(s): sha256(tr / f"checkpoint_{s}.zip") for s in steps},
            distillation="mean, 4 progress bins and sign of public slope x 4 bins, fitted on train carriers only. No checkpoint selection.",
        ),
    )
    angles = V6["scan"]["tune_angles_deg"]
    f = Plate(angles[0])
    samples = []
    rec = record("distill", f, dict(angles=angles, checkpoint=steps[-1]))

    def collect(obs):
        a = models[steps[-1]].predict(obs, deterministic=True)[0]
        if obs[63] == 0.75:
            samples.append([int(obs[66] >= 0), zone(obs), float(a[0])])
        return a

    begin = time.perf_counter()
    try:
        for i, angle in enumerate(angles):
            if i:
                f = Plate(angle)
            rollout(f, rec, residual_spec(base), 1.9, collect)
        data = np.asarray(samples)
        avg = float(data[:, 2].mean())
        zmeans = [float(data[data[:, 1] == i, 2].mean()) for i in range(4)]
        smeans = []
        for sign in (0, 1):
            byzone = []
            for i in range(4):
                selected = data[(data[:, 0] == sign) & (data[:, 1] == i), 2]
                byzone.append(float(selected.mean()) if len(selected) else zmeans[i])
            smeans.append(byzone)
        distilled = dict(
            mean=avg, progress=zmeans, sign_progress=smeans, slide_samples=len(samples)
        )
        rec.close(
            "COMPLETE",
            dict(episodes=4, wall_s=time.perf_counter() - begin, distilled=distilled),
        )
    except Exception as exc:
        rec.close("ERROR", dict(error=repr(exc)))
        raise
    methods = {}
    for name in ("fixed", "online", "schedule", "strong"):
        s = winners[name]
        if s not in [v[0] for v in methods.values()]:
            methods[name] = (s, None)
    methods["oracle"] = (spec("oracle", base["gain"], span=base["span"]), None)
    for s, model in models.items():
        methods[f"ppo_{s}"] = (
            residual_spec(base, f"ppo_{s}"),
            lambda o, m=model: m.predict(o, deterministic=True)[0],
        )
    for label, action in (
        ("constant", lambda o: [avg]),
        ("progress", lambda o: [zmeans[zone(o)]]),
        ("sign_progress", lambda o: [smeans[int(o[66] >= 0)][zone(o)]]),
    ):
        methods[label] = (residual_spec(base, label), action)
    f = Plate(testing["angles"][0])
    rec = record(
        "pilot_dev",
        f,
        dict(
            methods={k: v[0] for k, v in methods.items()},
            cases=testing,
            distill_sha256=sha256(output / "distill" / "ARTIFACT_MANIFEST.sha256"),
        ),
    )
    begin = time.perf_counter()
    try:
        for i, angle in enumerate(testing["angles"]):
            if i:
                f = Plate(angle)
            for gap in testing["gaps_mm"]:
                for name, (s, policy) in methods.items():
                    rollout(f, rec, s, gap, policy)
            print("paired", angle, len(rec.episodes), flush=True)
        rec.close(
            "COMPLETE", dict(episodes=len(rec.episodes), wall_s=time.perf_counter() - begin)
        )
    except Exception as exc:
        rec.close("ERROR", dict(error=repr(exc)))
        raise
