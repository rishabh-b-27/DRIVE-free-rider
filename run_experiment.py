"""Train one condition for one seed. Usage: python run_experiment.py CONDITION SEED [EPOCHS]"""
import csv, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "DRIVE")]
import numpy as np
import torch
import src.domains as domains
from agents import CONDITIONS

EPISODES, STEPS = 10, 150


def train(condition, seed, epochs, controller_cls=None):
    torch.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    params = dict(episodes_per_epoch=EPISODES, nr_epochs=epochs, nr_hidden_units=64, clip_norm=1,
                  learning_rate=0.001, torch_device=torch.device("cpu"), domain_name="Matrix-IPD",
                  drift="identity", observation_dim=2, algorithm_name=condition)
    if condition != "naive":
        params["mate_mode"] = "td_error"
    env, params = domains.make(params)
    ctrl = (controller_cls or CONDITIONS[condition])(params)
    rows = []
    for e in range(epochs):
        pay, coop = np.zeros(2), np.zeros(2)
        for _ in range(EPISODES):
            obs, done = env.reset(), False
            while not done:
                act, _ = ctrl.policy(obs)
                nxt, rew, done, info = env.step(act)
                pay += rew
                coop += np.array(act) == 0
                ctrl.update(obs, act, rew, nxt, done, info)
                obs = nxt
        rows.append([e, *(pay / (EPISODES * STEPS)), *(coop / (EPISODES * STEPS))])
    return rows


if __name__ == "__main__":
    cond, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    out = HERE / "data"; out.mkdir(exist_ok=True)
    rows = train(cond, seed, epochs)
    with open(out / f"{cond}_{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "payoff_A", "payoff_B", "coop_A", "coop_B"])
        w.writerows([[r[0], *(round(float(x), 5) for x in r[1:])] for r in rows])
