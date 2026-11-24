"""在 6000 步及累计 24000 步节点共用的 PPO 配置。"""

PARAMS = dict(
    n_steps=300,
    batch_size=75,
    n_epochs=5,
    learning_rate=0.0003,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    max_grad_norm=0.5,
    device="cpu",
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.8),
)
