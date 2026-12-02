"""Fixtures for runners round 14 (RL policies + environments).

Run with native/.work/runners14/venv (gymnasium 1.4, stable-baselines3 2.9):
    python make_runners14.py rl
Writes native/crates/engine/tests/fixtures/runners14/{*.zip, rl_expected.json}.
"""
import json, math, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../native/crates/engine/tests/fixtures/runners14")

ENVS = {"CartPole-v1": 2, "MountainCar-v0": 3, "Acrobot-v1": 3, "Pendulum-v1": None}


def action_at(env_id, i):
    n = ENVS[env_id]
    if n is None:
        return [2.5 * math.sin(i * 0.37)]
    return (i * 7 + i // 13) % n


def env_traces():
    import gymnasium as gym
    out = {}
    for env_id in ENVS:
        env = gym.make(env_id).unwrapped  # no TimeLimit: raw dynamics
        obs, _ = env.reset(seed=42)
        rec = {"reset": [float(x) for x in obs], "obs": {}, "resets": [], "reward_sum": 0.0}
        for i in range(1000):
            a = action_at(env_id, i)
            obs, r, term, trunc, _ = env.step(np.array(a, dtype=np.float32) if ENVS[env_id] is None else a)
            rec["reward_sum"] += float(r)
            if term:
                rec["resets"].append(i)
                obs, _ = env.reset()
            if i % 10 == 9 or term:
                rec["obs"][str(i)] = [float(x) for x in obs]
        out[env_id] = rec
    return out


def policies():
    import torch
    from stable_baselines3 import PPO, A2C, DQN, SAC, TD3
    import gymnasium as gym
    specs = [
        ("ppo_cartpole", PPO, "CartPole-v1", {}),
        ("a2c_acrobot", A2C, "Acrobot-v1", {}),
        ("dqn_mountaincar", DQN, "MountainCar-v0", {}),
        ("ppo_pendulum", PPO, "Pendulum-v1", {}),
        ("sac_pendulum", SAC, "Pendulum-v1", {}),
        ("td3_pendulum", TD3, "Pendulum-v1", {}),
        ("ppo_cartpole_relu", PPO, "CartPole-v1", {"activation_fn": torch.nn.ReLU}),
    ]
    out = {}
    for name, cls, env_id, kw in specs:
        torch.manual_seed(0)
        m = cls("MlpPolicy", env_id, policy_kwargs=dict(net_arch=[16, 16], **kw), seed=0)
        with torch.no_grad():  # random weights but not tiny: make outputs move
            for p in m.policy.parameters():
                p.mul_(3.0)
        m.save(os.path.join(OUT, name + ".zip"))
        env = gym.make(env_id)
        obs, _ = env.reset(seed=7)
        rows = []
        for i in range(12):
            act, _ = m.predict(obs, deterministic=True)
            row = {"obs": [float(x) for x in obs], "action": np.asarray(act).tolist()}
            t = torch.as_tensor(obs[None])
            with torch.no_grad():
                if cls in (PPO, A2C):
                    d = m.policy.get_distribution(t)
                    row["value"] = float(m.policy.predict_values(t)[0, 0])
                    if hasattr(d.distribution, "probs"):
                        row["probs"] = d.distribution.probs[0].tolist()
                    else:
                        row["mean"] = d.distribution.mean[0].tolist()
                elif cls is DQN:
                    row["q"] = m.q_net(t)[0].tolist()
            rows.append(row)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                obs, _ = env.reset()
        out[name] = {"env": env_id, "rows": rows}
    return out


def returns():
    """SB3 evaluate_policy-style returns for 3 seeded episodes per fixture policy."""
    from stable_baselines3 import PPO, A2C, DQN, SAC, TD3
    import gymnasium as gym
    cls = {"ppo": PPO, "a2c": A2C, "dqn": DQN, "sac": SAC, "td3": TD3}
    out = {}
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".zip"):
            continue
        name = f[:-4]
        m = cls[name.split("_")[0]].load(os.path.join(OUT, f))
        env_id = {"cartpole": "CartPole-v1", "acrobot": "Acrobot-v1", "mountaincar": "MountainCar-v0", "pendulum": "Pendulum-v1"}[name.split("_")[1]]
        rets = []
        for s in range(3):
            env = gym.make(env_id)
            obs, _ = env.reset(seed=100 + s)
            tot, done = 0.0, False
            while not done:
                a, _ = m.predict(obs, deterministic=True)
                obs, r, term, trunc, _ = env.step(a)
                tot += float(r)
                done = term or trunc
            rets.append(tot)
        out[name] = rets
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1:] == ["rl"]:
        exp = {"envs": env_traces(), "policies": policies()}
        exp["returns"] = returns()
        json.dump(exp, open(os.path.join(OUT, "rl_expected.json"), "w"))
        print("ok", sorted(os.listdir(OUT)))
