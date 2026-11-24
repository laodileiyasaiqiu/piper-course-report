"""单回合闭环扫描；外层按实验协议选择工况和策略。"""

from .v6_contact import Scan


def spec(method, gain, angle=0.0, span=1.0):
    return dict(method=method, gain=gain, angle=angle, span=span)


def rollout(f, rec, config, gap, policy=None):
    env = Scan(f, rec, **config)
    env.index = len(rec.episodes)
    obs, _ = env.reset(options=dict(case=(1, gap / 1000.0, 0.003)))
    while True:
        act = policy(obs) if policy else [0.0]
        obs, _, done, trunc, info = env.step(act)
        if done or trunc:
            return info["summary"]
