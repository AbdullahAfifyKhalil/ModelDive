"""Parity for runners round 14: RL policies and environments.

    native/.work/runners14/venv/bin/python parity_runners14.py [--real]

Fixtures: `cargo test -p modeldive-engine --test rl_runners14` (env dynamics 1000 steps,
SB3 predict on observations, seeded returns). --real: the SB3 zoo models in
native/.work/runners14/models/dl — per-episode returns over seeds 0..9 vs SB3 + Gymnasium.
"""
import json, os, pickle, subprocess, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "../../native")
BIN = os.path.join(NATIVE, "target/release/modeldive")
DL = os.path.join(NATIVE, ".work/runners14/models/dl")
ok = True

if "--real" in sys.argv:
    # The real models need gymnasium + stable-baselines3: use the round's own venv when this
    # interpreter lacks them, or skip the real part with a clear message.
    try:
        import gymnasium, stable_baselines3  # noqa: F401
    except ImportError:
        venv = os.path.join(NATIVE, ".work/runners14/venv/bin/python")
        if os.path.exists(venv) and not os.environ.get("MODELDIVE_R14_REEXEC"):
            os.execve(venv, [venv, os.path.abspath(__file__), *sys.argv[1:]], {**os.environ, "MODELDIVE_R14_REEXEC": "1"})
        print("skip real SB3 models: gymnasium / stable-baselines3 not installed and no venv at native/.work/runners14/venv")
        sys.argv.remove("--real")

r = subprocess.run(["cargo", "test", "--release", "-q", "-p", "modeldive-engine", "--test", "rl_runners14"], cwd=NATIVE, capture_output=True, text=True,
                   env={**os.environ, "PATH": os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin:") + os.environ["PATH"]})
print("fixtures (env dynamics, SB3 predict, seeded returns):", "ok" if r.returncode == 0 else "FAIL\n" + r.stdout[-2000:] + r.stderr[-2000:])
ok &= r.returncode == 0

if "--real" in sys.argv:
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import PPO, A2C, DQN, SAC, TD3
    # The reference must be deterministic: with several intra-op threads torch's float32 GEMM
    # splits its sums by the threads it gets, so under load the last bits of an action can move
    # and, in chaotic environments (Acrobot, Pendulum), flip a later action and change a return.
    # One thread and deterministic kernels make the SB3 side repeatable; ours accumulates in f64.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    algos = {"ppo": PPO, "a2c": A2C, "dqn": DQN, "sac": SAC, "td3": TD3}
    custom = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0, "exploration_schedule": lambda _: 0.0}
    for f in sorted(os.listdir(DL)):
        if not f.endswith(".zip"):
            continue
        name = f[:-4]
        algo, env_id = name.split("-", 1)
        e0 = gym.make(env_id)
        m = algos[algo].load(os.path.join(DL, f), custom_objects={**custom, "observation_space": e0.observation_space, "action_space": e0.action_space}, device="cpu")
        norm = None
        pk = os.path.join(DL, name + ".vec_normalize.pkl")
        if os.path.exists(pk):
            sys.modules.setdefault("gym", gym)  # old zoo pickles name `gym`
            vn = pickle.load(open(pk, "rb"))
            norm = lambda o, vn=vn: np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs).astype(np.float32)
        ref = []
        for s in range(10):
            env = gym.make(env_id)
            obs, _ = env.reset(seed=s)
            tot, done = 0.0, False
            while not done:
                a, _ = m.predict(norm(obs) if norm else obs, deterministic=True)
                obs, rew, term, trunc, _ = env.step(a)
                tot += float(rew)
                done = term or trunc
            ref.append(tot)
        run = subprocess.run([BIN, "rl", os.path.join(DL, f), "episodes=10", "seed=0"], capture_output=True, text=True, timeout=600)
        if run.returncode != 0:
            print(f"{name}: modeldive rl failed: {run.stderr[-500:]}")
            ok = False
            continue
        out = json.loads(run.stdout)
        ours = out["returns"]
        diff = max(abs(a - b) for a, b in zip(ours, ref))
        good = diff <= 1e-3 * max(1.0, max(abs(x) for x in ref))
        zoo = json.load(open(os.path.join(DL, name + ".results.json")))["mean_reward"]
        print(f"{name:22s} ours mean {np.mean(ours):9.3f}  sb3 mean {np.mean(ref):9.3f}  max|Δ| {diff:.2e}  zoo card {zoo:9.3f}  {'ok' if good else 'FAIL'}")
        ok &= good
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
